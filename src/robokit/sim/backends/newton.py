# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportMissingImports=false
# pyright: reportOperatorIssue=false
"""`NewtonSim`: `Sim`'s worlds stepped by Newton, on its MuJoCo Warp solver or on Featherstone."""

import re
import xml.etree.ElementTree as ET
from typing import Any, Literal, Optional, Union

import mujoco
import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp

from robokit.sim.backend import NewtonConfig
from robokit.sim.backends.engine import EngineSim
from robokit.sim.mjcf_scene import to_mjcf
from robokit.sim.particles import ParticleMaterial
from robokit.xform.numpy.rotation_conversions import quaternion_to_matrix


_FIELDS = {  # the model fields Newton takes per world, by the change its solver is told of
    "BODY_INERTIAL_PROPERTIES": ("body_mass", "body_inertia", "body_iquat", "body_ipos"),
    "SHAPE_PROPERTIES": ("geom_friction",),
    "JOINT_DOF_PROPERTIES": ("dof_armature", "dof_damping", "dof_frictionloss"),
    "ACTUATOR_PROPERTIES": ("actuator_gainprm", "actuator_biasprm"),
}


@wp.func
def _qfrc(
    w: int,
    d: int,
    applied: wp.array2d(dtype=float),
    actuator: wp.array2d(dtype=float),
    passive: wp.array2d(dtype=float),
    own: float,
) -> wp.vec3:
    """Dofs `d` to `d + 2`'s generalized forces: applied, plus (`own` = 1) MuJoCo's actuator and passive ones."""
    f = wp.vec3(0.0, 0.0, 0.0)
    for k in range(wp.min(3, applied.shape[1] - d)):
        f[k] = applied[w, d + k] + own * (actuator[w, d + k] + passive[w, d + k])
    return f


@wp.kernel
def _push_kernel(
    jnt_type: wp.array(dtype=int),
    jnt_link: wp.array(dtype=int),
    adr: wp.array2d(dtype=int),
    body_link: wp.array(dtype=int),
    mocap_joint: wp.array(dtype=int),
    qpos0: wp.array2d(dtype=float),
    body_com: wp.array2d(dtype=wp.vec3),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    qfrc_applied: wp.array2d(dtype=float),
    qfrc_actuator: wp.array2d(dtype=float),
    qfrc_passive: wp.array2d(dtype=float),
    own: float,
    coupled: bool,
    xfrc_applied: wp.array2d(dtype=wp.spatial_vector),
    mocap_pos: wp.array2d(dtype=wp.vec3),
    mocap_quat: wp.array2d(dtype=wp.quat),
    joint_q: wp.array2d(dtype=float),
    joint_qd: wp.array2d(dtype=float),
    joint_f: wp.array2d(dtype=float),
    body_f: wp.array2d(dtype=wp.spatial_vector),
    joint_X_p: wp.array2d(dtype=wp.transform),
    rigid_X_p: wp.array2d(dtype=wp.transform),
):
    """MuJoCo's state and inputs as Newton's: joint `i` (`adr`: qpos, dof, joint_q, joint_qd addresses), body `i`."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    if i > 0 and i < body_link.shape[0] and body_link[i] >= 0:  # a world wrench at the center of mass, on its link
        body_f[w, body_link[i]] = xfrc_applied[w, i]
    if i < mocap_joint.shape[0] and mocap_joint[i] >= 0:  # a mocap body Newton has: its fixed root joint's frame
        q = mocap_quat[w, i]  # wxyz
        frame = wp.transform(mocap_pos[w, i], wp.quat(q[1], q[2], q[3], q[0]))
        joint_X_p[w, mocap_joint[i]] = frame
        if coupled:
            rigid_X_p[w, mocap_joint[i]] = frame
    if i < jnt_type.shape[0]:
        a, d, jq, jv = adr[i, 0], adr[i, 1], adr[i, 2], adr[i, 3]
        if jnt_type[i] == 0:  # free: Newton's xyzw; its velocity the center of mass's, its wrench at it, in the world
            q = wp.quat(qpos[w, a + 4], qpos[w, a + 5], qpos[w, a + 6], qpos[w, a + 3])
            c = wp.quat_rotate(q, body_com[w, jnt_link[i]])
            omega = wp.quat_rotate(q, wp.vec3(qvel[w, d + 3], qvel[w, d + 4], qvel[w, d + 5]))
            v = wp.vec3(qvel[w, d], qvel[w, d + 1], qvel[w, d + 2]) + wp.cross(omega, c)
            force = _qfrc(w, d, qfrc_applied, qfrc_actuator, qfrc_passive, own)
            torque = wp.quat_rotate(q, _qfrc(w, d + 3, qfrc_applied, qfrc_actuator, qfrc_passive, own))
            torque = torque - wp.cross(c, force)  # MuJoCo's about the body's origin, in its frame
            for k in range(3):
                joint_q[w, jq + k] = qpos[w, a + k]
                joint_qd[w, jv + k] = v[k]
                joint_qd[w, jv + 3 + k] = omega[k]
                joint_f[w, jv + k] = force[k]
                joint_f[w, jv + 3 + k] = torque[k]
            for k in range(4):
                joint_q[w, jq + 3 + k] = q[k]
        elif jnt_type[i] == 1:  # ball: Newton's xyzw, its angular velocity and torque in the parent's frame
            q = wp.quat(qpos[w, a + 1], qpos[w, a + 2], qpos[w, a + 3], qpos[w, a])
            omega = wp.quat_rotate(q, wp.vec3(qvel[w, d], qvel[w, d + 1], qvel[w, d + 2]))
            torque = wp.quat_rotate(q, _qfrc(w, d, qfrc_applied, qfrc_actuator, qfrc_passive, own))
            for k in range(3):
                joint_qd[w, jv + k] = omega[k]
                joint_f[w, jv + k] = torque[k]
            for k in range(4):
                joint_q[w, jq + k] = q[k]
        else:  # slide, hinge: Newton's from the reference position
            joint_q[w, jq] = qpos[w, a] - qpos0[w % qpos0.shape[0], a]
            joint_qd[w, jv] = qvel[w, d]
            joint_f[w, jv] = _qfrc(w, d, qfrc_applied, qfrc_actuator, qfrc_passive, own)[0]


@wp.kernel
def _pull_kernel(
    jnt_type: wp.array(dtype=int),
    jnt_link: wp.array(dtype=int),
    adr: wp.array2d(dtype=int),
    qpos0: wp.array2d(dtype=float),
    body_com: wp.array2d(dtype=wp.vec3),
    joint_q: wp.array2d(dtype=float),
    joint_qd: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
):
    """Newton's joint state as MuJoCo's `qpos`, `qvel`: `_push_kernel`'s inverse."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    a, d, jq, jv = adr[i, 0], adr[i, 1], adr[i, 2], adr[i, 3]
    if jnt_type[i] == 0:
        q = wp.quat(joint_q[w, jq + 3], joint_q[w, jq + 4], joint_q[w, jq + 5], joint_q[w, jq + 6])
        omega = wp.vec3(joint_qd[w, jv + 3], joint_qd[w, jv + 4], joint_qd[w, jv + 5])
        v = wp.vec3(joint_qd[w, jv], joint_qd[w, jv + 1], joint_qd[w, jv + 2])
        v = v - wp.cross(omega, wp.quat_rotate(q, body_com[w, jnt_link[i]]))
        omega = wp.quat_rotate_inv(q, omega)
        for k in range(3):
            qpos[w, a + k] = joint_q[w, jq + k]
            qpos[w, a + 4 + k] = q[k]
            qvel[w, d + k] = v[k]
            qvel[w, d + 3 + k] = omega[k]
        qpos[w, a + 3] = q[3]
    elif jnt_type[i] == 1:
        q = wp.quat(joint_q[w, jq], joint_q[w, jq + 1], joint_q[w, jq + 2], joint_q[w, jq + 3])
        omega = wp.quat_rotate_inv(q, wp.vec3(joint_qd[w, jv], joint_qd[w, jv + 1], joint_qd[w, jv + 2]))
        for k in range(3):
            qpos[w, a + 1 + k] = q[k]
            qvel[w, d + k] = omega[k]
        qpos[w, a] = q[3]
    else:
        qpos[w, a] = joint_q[w, jq] + qpos0[w % qpos0.shape[0], a]
        qvel[w, d] = joint_qd[w, jv]


class NewtonSim(EngineSim):
    """`Sim`'s worlds stepped by Newton (`EngineSim`) on its model of each world's scene (`to_mjcf`, `add_mjcf`).

    Args:
        args: `Sim`'s (`data`, `substeps`, `njmax`, `nconmax`, `key`, `device`, `dt`).
        config: `NewtonConfig()` by default: MuJoCo's actuators on `"mjwarp"`, its forces each step on `"featherstone"`.

    Example:
        >>> # xdoctest: +REQUIRES(module:newton)
        >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><freejoint/>'
        >>> model = mujoco.MjModel.from_xml_string(xml + '<geom size=".1"/></body></worldbody></mujoco>')
        >>> sim = NewtonSim(model, nworld=2, substeps=250, device="cpu")
        >>> sim.step()  # 0.5 s: onto the plane
        >>> [round(float(z), 2) for z in sim.data.qpos.numpy()[:, 2]], sim.data.xpos.shape
        ([0.1, 0.1], (2, 2))
    """

    physics: str = "newton"

    def __init__(
        self,
        model: Any,
        nworld: Any,
        *args: Any,
        config: Optional[NewtonConfig] = None,
        deformable: Any = None,
        **kwargs: Any,
    ):
        super().__init__(model, nworld, *args, **kwargs)
        config = self._args["config"] = config or NewtonConfig()
        if config.solver not in ("mjwarp", "featherstone"):
            raise ValueError(f"unknown Newton solver {config.solver!r}: 'mjwarp' or 'featherstone'")
        if deformable is not None and config.solver != "mjwarp":
            raise ValueError("Newton coupling requires its MuJoCo Warp solver")

        particles = isinstance(deformable, ParticleMaterial)
        deformables: Any = None
        if particles:
            from robokit.sim.backends import newton_particles as deformables
        elif deformable is not None:
            from robokit.sim.backends import newton_rods as deformables

        m, nw, featherstone = self.mjm, self.nworld, config.solver == "featherstone"

        # Newton's model: each world its scene's (several scenes: each compiled again, the unused ones not)
        scenes = self._args["model"]
        single = isinstance(scenes, (mujoco.MjModel, mujoco.MjSpec))
        models = [m] if single else [s.compile() if n else None for s, n in zip(scenes, self._counts)]
        gravity = (0.0, 0.0, 0.0) if m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY else tuple(m.opt.gravity)
        world, first = newton.ModelBuilder(gravity=gravity), None
        rod_names, rigid = None, (0, 0, 0)
        # Mocap leaves that only show stay ours: Newton excludes collider-less body pairs one by one (30 min for 1,000)
        shown = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
        shown[np.r_[m.pair_geom1, m.pair_geom2, m.wrap_objid[(m.wrap_type == 4) | (m.wrap_type == 5)]]] = False
        named = np.r_[m.body_parentid[1:], m.site_bodyid, m.eq_obj1id, m.eq_obj2id]
        pictures = {
            m.body(b).name
            for b in np.flatnonzero((m.body_mocapid >= 0) & (m.body_geomnum > 0) & ~np.isin(np.arange(m.nbody), named))
            if m.body(b).name and shown[m.body_geomadr[b] : m.body_geomadr[b] + m.body_geomnum[b]].all()
        }
        for scene, count in zip(models, self._counts):
            if not count:
                continue
            root, data = ET.fromstring(to_mjcf(scene, split_joints=True)), mujoco.MjData(scene)  # one joint per link
            mujoco.mj_kinematics(scene, data)
            parents = {child: parent for parent in root.iter() for child in parent}
            for g in np.flatnonzero((scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) & (scene.geom_bodyid > 0)):
                if scene.body_weldid[scene.geom_bodyid[g]] == 0:  # a static body's plane: on the world, as Newton's
                    name = scene.geom(g).name or f"geom{g}"  # as `to_mjcf` names it
                    geom, quat = next(e for e in root.iter("geom") if e.get("name") == name), np.zeros(4)
                    parents[geom].remove(geom)
                    root.find("worldbody").append(geom)
                    mujoco.mju_mat2Quat(quat, data.geom_xmat[g])
                    geom.set("pos", " ".join(map(str, data.geom_xpos[g])))
                    geom.set("quat", " ".join(map(str, quat)))
            for body in [e for e in root.iter("body") if e.get("name") in pictures]:
                parents[body].remove(body)
            if first is None:  # Newton's bodies as `add_mjcf` adds them: each MuJoCo body's link, each joint's
                order = {e.get("name"): k for k, e in enumerate(root.iter("body"))}
                holder = {joint.get("name"): e.get("name") for e in root.iter("body") for joint in e.findall("joint")}
                body_link = np.array(
                    [-1] + [order.get(scene.body(b).name or f"body{b}", -1) for b in range(1, m.nbody)]
                )
                joint_link = [order[holder[scene.joint(j).name or f"joint{j}"]] for j in range(m.njnt)]  # `to_mjcf`'s
                links = len(order)
            b = newton.ModelBuilder(gravity=gravity)
            b.add_mjcf(  # MuJoCo's actuators, by `ctrl`; its equalities as its own, not Newton's loop joints
                ET.tostring(root, encoding="unicode"), ctrl_direct=True, convert_mjc_equality_constraints=False
            )
            rigid = (b.body_count, b.joint_count, b.joint_coord_count)
            if rigid != (links, links, m.nq):
                raise ValueError("Newton's model does not match the scene's bodies and joints")
            if particles:
                deformables.build_particles(b, deformable)
            elif deformables is not None:
                rod_names = deformables.build_rods(b, deformable)
            if featherstone:  # its penalties; MuJoCo's passive and actuator forces drive the joints
                values = {"shape_material_ke": config.contact_ke, "shape_material_kd": config.contact_kd,
                          "shape_material_kf": config.contact_kf, "joint_limit_ke": config.limit_ke,
                          "joint_limit_kd": config.limit_kd, "joint_damping": 0.0, "joint_stiffness": 0.0,
                          "joint_target_ke": 0.0, "joint_target_kd": 0.0}  # fmt: skip
                for name, value in values.items():
                    getattr(b, name)[:] = [value] * len(getattr(b, name))
            world.replicate(b, int(count))
            first = first or b
        if rod_names is not None:
            world.color()
        # MuJoCo's compiler checked the inertias; Newton's check would raise small ones (the links' to 1e-6 kg m^2)
        nm = self.newton_model = world.finalize(device=self.device, skip_validation_inertia=True)
        self._state, self._control = nm.state(), nm.control()
        self._coupled = self._rods = self.deformable = None
        if featherstone:
            self._solver = newton.solvers.SolverFeatherstone(nm, angular_damping=0.0)
            self._pipeline = newton.CollisionPipeline(nm)
            self._contacts = self._pipeline.contacts()
        elif deformables is None:
            sizes = {k: self._args[k] for k in ("njmax", "nconmax") if self._args[k] is not None}
            multiccd = not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD  # Newton's default: off
            self._solver = newton.solvers.SolverMuJoCo(
                nm, enable_multiccd=multiccd, kinematic_switchable_roots=False, **sizes
            )  # no inactive welds on the free bodies
            self._solver.mjw_model.opt.warn_overflow = 0  # caps on purpose, as `Sim`'s
        self._featherstone = featherstone

        # Each joint's qpos, dof, Newton's joint_q and joint_qd addresses (its link's joint), each Newton dof's dof
        q_start, qd_start = np.asarray(first.joint_q_start)[joint_link], np.asarray(first.joint_qd_start)[joint_link]
        adr = np.stack([m.jnt_qposadr, m.jnt_dofadr, q_start, qd_start], 1)
        self._dofs = np.zeros(m.nv, dtype=int)  # each Newton dof's
        for j in range(m.njnt):
            n = (6, 3, 1, 1)[m.jnt_type[j]]
            self._dofs[adr[j, 3] : adr[j, 3] + n] = np.arange(adr[j, 1], adr[j, 1] + n)
        # Each Newton shape's world and geom: by name in its world's scene, then in the merge (unnamed ones by place)
        shapes, scene_of, geoms, colliders = [], np.repeat(np.arange(len(models)), self._counts), {}, []
        bodies, shape_world = nm.shape_body.numpy(), nm.shape_world.numpy()
        for s, (label, body, w) in enumerate(zip(nm.shape_label, bodies, shape_world)):
            if (
                not 0 <= w < nw
                or (body >= 0 and body % first.body_count >= rigid[0])
                or (body < 0 and "/worldbody/" not in label)
            ):
                continue
            name = label[len(nm.body_label[body]) + 1 :] if body >= 0 else label.split("/worldbody/", 1)[1]
            key = (scene_of[w], name)
            if key not in geoms:
                scene, g = models[key[0]], -1
                local = mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, name)
                if local < 0 and re.fullmatch(r"geom\d+", name):  # unnamed, as `to_mjcf` calls it
                    local = int(name[4:])
                if local >= 0 and scene.geom(local).name:
                    g = m.geom(scene.geom(local).name).id
                elif local >= 0:
                    owner = scene.geom_bodyid[local]
                    g = m.body_geomadr[owner] + local - scene.body_geomadr[owner]
                geoms[key] = g
            if w >= 0 and geoms[key] >= 0:
                shapes.append((s, w, geoms[key]))
            if particles and name in deformable.colliders:
                colliders.append(s)
        self._shapes = np.array(shapes, dtype=int).reshape(-1, 3)
        with wp.ScopedDevice(self.device):
            if deformables is not None:

                def rigid_factory(view: Any) -> Any:
                    sizes = {k: self._args[k] for k in ("njmax", "nconmax") if self._args[k] is not None}
                    return newton.solvers.SolverMuJoCo(
                        view, use_mujoco_contacts=False, kinematic_switchable_roots=False, **sizes
                    )

                # Replication appends each world's rods after its rigid bodies and joints.
                rigid_bodies = [i for i in range(nm.body_count) if i % first.body_count < rigid[0]]
                rigid_joints = [i for i in range(nm.joint_count) if i % first.joint_count < rigid[1]]
                if particles:
                    proxy = [body_link[m.body(name).id] for name in deformable.proxy_bodies]
                    proxy = [w * first.body_count + b for w in range(nw) for b in proxy]
                    if len(colliders) != nw * len(deformable.colliders):
                        raise ValueError("a particle collider name does not identify one geom per world")
                    self._coupled, self._solver, self._pipeline = deformables.build_solver(
                        nm, rigid_bodies, rigid_joints, proxy, colliders, rigid_factory, config.substeps, deformable
                    )
                    self.deformable = deformables.ParticleState(nm, self._state, nw)
                else:
                    rods = [i for i in range(nm.body_count) if i % first.body_count >= rigid[0]]
                    joints = [i for i in range(nm.joint_count) if i % first.joint_count >= rigid[1]]
                    self._coupled, self._solver, self._pipeline = deformables.build_solver(
                        nm, rigid_bodies, rigid_joints, rods, joints, rigid_factory, deformable
                    )
                self._contacts = self._pipeline.contacts()
                self._coupled.prepare_contacts(self._contacts)
                self._next_state = nm.state()
                self._coupled_substeps = 1 if particles else config.substeps
                self._rigid_joints = wp.array(np.isin(np.arange(nm.joint_count), rigid_joints), dtype=bool)
                self._coupling_mask = wp.zeros(nw + 1, dtype=bool)
                if not particles:
                    self._rods = self.deformable = deformables.RodState(
                        nm,
                        self._state,
                        self._contacts,
                        nw,
                        rod_names,
                        {m.body(i).name: b for i, b in enumerate(body_link) if i},
                        deformable,
                    )
                self._solver.mjw_model.opt.warn_overflow = 0
            self._index = [wp.array(m.jnt_type, dtype=int), wp.array(body_link[m.jnt_bodyid], dtype=int)]
            self._index.append(wp.array(adr, dtype=int))
            self._body_link, self._links = wp.array(body_link, dtype=int), body_link[1:]
            self._mocap_joint = wp.array(body_link[np.argsort(m.body_mocapid)[m.nbody - m.nmocap :]], dtype=int)
            self._pushed = {f: self._rows(f) for fields in _FIELDS.values() for f in fields}  # Newton's from the scene
            for f in _FIELDS["JOINT_DOF_PROPERTIES"]:  # Newton's importer drops a free joint's: ours, pushed once
                self._pushed[f] = np.full_like(self._pushed[f], np.nan)
            self._push_model(np.ones(nw, dtype=bool))
            self._push()  # allocates the solver's buffers before any graph capture
            self._advance(float(m.opt.timestep))
            if self._coupled is not None:
                self.deformable.reset(wp.full(nw, True, dtype=bool))
                self._coupled.reset(self._state)
        self._ready = True

    def step(self, refresh: Union[bool, Literal["kinematics"]] = False, *, rollout: bool = False):
        """`EngineSim.step`, as one cached CUDA graph on a GPU."""
        self._launch("newton_step", lambda: EngineSim.step(self, refresh))

    def reset(self, mask: wp.array):
        """Reset the same worlds in MuJoCo's buffers and in the coupled physics state."""
        super().reset(mask)
        if not self.__dict__.get("_ready") or self._coupled is None:
            return
        selected = mask.numpy()
        if not selected.any():
            return
        present = mask if mask.device == self.device else wp.clone(mask, device=self.device)
        with wp.ScopedDevice(self.device):
            self.deformable.reset(present)
            self._push()
            s, nm = self._state, self.newton_model
            newton.eval_fk(nm, s.joint_q, s.joint_qd, s, joint_mask=self._rigid_joints)
            if selected.all():
                self._coupled.reset(s)
            else:
                wp.copy(self._coupling_mask, present)
                self._coupled.reset(s, world_mask=self._coupling_mask)

    def _rows(self, field: str) -> np.ndarray:
        """Our model's `field`, a row per world."""
        x = getattr(self._m, field).numpy()
        return x[np.arange(self.nworld) % len(x)]

    def _push(self):
        m, d, nm, nw = self._m, self._d, self.newton_model, self.nworld
        if self._featherstone:  # MuJoCo's actuator and passive forces at the state and `ctrl` as they are
            mjw.fwd_kinematics(m, d)
            mjw.transmission(m, d)
            mjw.fwd_velocity(m, d)
            mjw.fwd_actuation(m, d)
        elif self.mjm.nu:
            wp.copy(self._control.mujoco.ctrl.reshape((nw, -1)), d.ctrl)
            if self.mjm.na:
                wp.copy(self._solver.mjw_data.act, d.act)
        s, c = self._state, self._control
        rigid_X_p = nm.joint_X_p if self._coupled is None else self._solver.model.joint_X_p
        wp.launch(
            _push_kernel,
            dim=(nw, max(self.mjm.njnt, self.mjm.nbody, self.mjm.nmocap)),
            inputs=[*self._index, self._body_link, self._mocap_joint, m.qpos0, nm.body_com.reshape((nw, -1)), d.qpos, d.qvel,
                    d.qfrc_applied, d.qfrc_actuator, d.qfrc_passive, float(self._featherstone),
                    self._coupled is not None, d.xfrc_applied,
                    d.mocap_pos, d.mocap_quat],
            outputs=[s.joint_q.reshape((nw, -1)), s.joint_qd.reshape((nw, -1)), c.joint_f.reshape((nw, -1)),
                     s.body_f.reshape((nw, -1)), nm.joint_X_p.reshape((nw, -1)), rigid_X_p.reshape((nw, -1))],
            device=self.device,
        )  # fmt: skip

    def _advance(self, dt: float):
        s, nm, substeps = self._state, self.newton_model, self._args["config"].substeps
        with wp.ScopedDevice(self.device):
            if self._coupled is not None:
                newton.eval_fk(nm, s.joint_q, s.joint_qd, s, joint_mask=self._rigid_joints)
                for step in range(self._coupled_substeps):
                    self._pipeline.collide(s, self._contacts)
                    if self._rods is not None and step == self._coupled_substeps - 1:
                        self._rods.capture_contact_frames()
                    self._coupled.step(s, self._next_state, self._control, self._contacts, dt / self._coupled_substeps)
                    s.assign(self._next_state)
                return
            if not self._featherstone:
                self._solver.step(s, s, self._control, None, dt)
                return
            contacts = None if self.mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT else self._contacts
            for _ in range(substeps):
                newton.eval_fk(nm, s.joint_q, s.joint_qd, s)  # the bodies at `qpos`, for the collisions
                if contacts is not None:
                    self._pipeline.collide(s, contacts)
                self._solver.step(s, s, self._control, contacts, dt / substeps)

    def _pull(self):
        d, nw, s = self._d, self.nworld, self._state
        inputs = [*self._index, self._m.qpos0, self.newton_model.body_com.reshape((nw, -1))]
        inputs += [s.joint_q.reshape((nw, -1)), s.joint_qd.reshape((nw, -1))]
        wp.launch(_pull_kernel, dim=(nw, self.mjm.njnt), inputs=inputs, outputs=[d.qpos, d.qvel], device=self.device)
        if not self._featherstone and self.mjm.na:
            wp.copy(d.act, self._solver.mjw_data.act)

    def _push_model(self, mask: np.ndarray):
        """The masked worlds' inertias, friction, dof armature, damping, frictionloss, actuator gains: if changed."""
        nm, nw, flags = self.newton_model, self.nworld, 0
        if not mask.any():
            return
        new = {f: self._rows(f) for f in self._pushed}
        changed = {f: mask & (x != self._pushed[f]).reshape(nw, -1).any(1) for f, x in new.items()}

        def write(array: wp.array, value: np.ndarray, worlds: np.ndarray, index: Any = slice(None)):
            x = array.numpy()
            x = x.reshape(nw, -1, *x.shape[1:])  # (world * item, ...) as (world, item, ...)
            rows = x[worlds]
            rows[:, index] = value[worlds]
            x[worlds] = rows
            array.assign(x.reshape(-1, *x.shape[2:]))

        for flag, fields in _FIELDS.items():
            worlds = np.any([changed[f] for f in fields], 0)
            if not worlds.any() or (flag == "ACTUATOR_PROPERTIES" and self._featherstone):  # its actuators are ours
                continue
            flags |= int(newton.ModelFlags[flag])
            if flag == "BODY_INERTIAL_PROPERTIES":
                has = np.flatnonzero(self._links >= 0) + 1  # the bodies Newton has, and their links
                R, links = quaternion_to_matrix(new["body_iquat"][:, has]), self._links[has - 1]
                write(nm.body_mass, new["body_mass"][:, has], worlds, links)
                write(nm.body_inertia, R @ (new["body_inertia"][:, has, :, None] * R.swapaxes(-1, -2)), worlds, links)
                write(nm.body_com, new["body_ipos"][:, has], worlds, links)
            elif flag == "SHAPE_PROPERTIES":
                shape, world, geom = self._shapes[worlds[self._shapes[:, 1]]].T
                for k, name in enumerate(
                    ("shape_material_mu", "shape_material_mu_torsional", "shape_material_mu_rolling")
                ):
                    x = getattr(nm, name).numpy()
                    x[shape] = new["geom_friction"][world, geom, k]
                    getattr(nm, name).assign(x)
            elif flag == "JOINT_DOF_PROPERTIES":
                dofs = slice(len(self._dofs))
                write(nm.joint_armature, new["dof_armature"][:, self._dofs], worlds, dofs)
                write(nm.joint_friction, new["dof_frictionloss"][:, self._dofs], worlds, dofs)
                if not self._featherstone:  # Featherstone's damping: MuJoCo's passive forces
                    write(nm.joint_damping, new["dof_damping"][:, self._dofs], worlds, dofs)
            else:
                write(nm.mujoco.actuator_gainprm, new["actuator_gainprm"], worlds)
                write(nm.mujoco.actuator_biasprm, new["actuator_biasprm"], worlds)
            for f in fields:
                self._pushed[f][worlds] = new[f][worlds]
        if flags:
            (self._solver if self._coupled is None else self._coupled).notify_model_changed(flags)


__all__ = ["NewtonSim"]
