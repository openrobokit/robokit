"""A retargeted full-body clip in physics: G1 + Inspire on a free pelvis, its objects free, the room fixed."""

import re
from typing import Any, Dict, List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import trimesh

from robokit.assets.robots.assembly import g1_inspire
from robokit.helpers.full_body_retargeting.clip import FullBodyClip
from robokit.robo import Robot
from robokit.sim import build_sim
from robokit.xform.numpy import quaternion_invert, quaternion_multiply, quaternion_to_axis_angle, quaternion_to_matrix


DT = 0.01  # the scene's step, s
FRICTION = 1.5


def robot_spec() -> mujoco.MjSpec:
    """The G1 + Inspire URDF, each mesh from the file it names (a `.obj` over a `.glb`; a `.glb`'s read as vertices).

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)  # (a recent MuJoCo: a static MjSpec.from_file)
        >>> robot_spec().compile().nu  # no actuators yet: `physics_scene` adds them
        0
    """
    files: Dict[str, Any] = {}  # by stem, as MuJoCo names a URDF's meshes
    for name in re.findall(r'filename="([^"]+)"', g1_inspire.URDF_PATH.read_text()):
        path = (g1_inspire.URDF_PATH.parent / name).resolve()
        if path.suffix != ".glb" or path.stem not in files:
            files[path.stem] = path
    spec = mujoco.MjSpec.from_file(str(g1_inspire.URDF_PATH))
    for mesh in spec.meshes:
        path = files[mesh.file.rsplit("/", 1)[-1].rsplit(".", 1)[0]]
        if path.suffix == ".glb":  # MuJoCo reads no glTF
            glb = trimesh.load(str(path), force="mesh")
            mesh.file, mesh.uservert, mesh.userface = "", glb.vertices.ravel(), glb.faces.ravel()
        else:
            mesh.file = str(path)
    spec.meshdir = ""
    return spec


def _parts(mesh: trimesh.Trimesh, cell: float, up: np.ndarray) -> List[trimesh.Trimesh]:
    """SPIDER's convex parts: each `cell` grid cell's hull, flat ones dropped; a sheet (GRAB's table) 1 cm thick."""
    vertices = mesh.vertices
    _, index = np.unique(np.floor(vertices / cell).astype(int), axis=0, return_inverse=True)
    axis = np.linalg.svd(vertices - vertices.mean(0), full_matrices=False)[2][-1]
    if np.ptp(vertices @ axis) < 0.01:  # a sheet: a second layer 1 cm under it, in its cells
        vertices = np.r_[vertices, vertices - 0.01 * (axis if axis @ up >= 0 else -axis)]
        index = np.r_[index.ravel(), index.ravel()]
    parts = []
    for i in range(index.max() + 1):
        points = vertices[index.ravel() == i]
        if len(points) >= 8 and np.linalg.matrix_rank(points - points.mean(0), tol=1e-4) == 3:
            hull = trimesh.Trimesh(points).convex_hull
            if hull.volume > 1e-7:
                parts.append(hull)
    if not parts and len(vertices) >= 4 and np.linalg.matrix_rank(vertices - vertices.mean(0), tol=1e-4) == 3:
        parts = [trimesh.Trimesh(vertices).convex_hull]  # small: one hull
    return parts  # (none for a degenerate mesh)


def physics_scene(clip: FullBodyClip, qpos: np.ndarray) -> Tuple[mujoco.MjSpec, Dict[str, Any]]:
    """A retargeted clip in physics (G1 + Inspire, its objects, the room), and its `hoi_tracking` reference at 10 ms.

    Args:
        clip: A clip of `load_clip(..., load_scene=True)` (or without its room).
        qpos: Its retarget `(F, 7 + dofs + 7 * objects)`, as `solve_grasp_refine`'s.

    Returns:
        The scene and its reference: `qpos`, `qvel`, `weight` per dof, `steps`.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_PARAHOME_DOCS==1)
        >>> from robokit.helpers.full_body_retargeting import FullBodyRetargeter, find_intervals, load_clip
        >>> from robokit.helpers.full_body_retargeting import solve_grasp_refine
        >>> clip = load_clip(find_intervals("parahome", "s1")[2], load_scene=True)
        >>> spec, reference = physics_scene(clip, solve_grasp_refine(clip, FullBodyRetargeter()).qpos)
        >>> reference["qpos"].shape[1] == spec.compile().nq
        True
    """
    # --- robot: a free pelvis, stiff servos (SPIDER's G1: kp 500), armature, the soles' spheres on the floor ---
    spec = robot_spec()
    spec.compiler.fusestatic = False
    option = spec.option
    option.timestep, option.iterations, option.ls_iterations = DT, 20, 50
    option.integrator, option.cone = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC
    option.impratio = 10.0
    spec.body("pelvis").add_freejoint(name="pelvis")
    for body in spec.bodies:
        for geom in body.geoms:  # the ankle housings' meshes don't touch the floor; the soles' spheres do
            geom.contype, geom.conaffinity = (0, 0) if body.name.endswith("ankle_pitch_link") else (2, 1)
            geom.rgba, geom.friction = [0.75, 0.75, 0.78, 1], [FRICTION, 0.005, 0.0001]
    names = Robot.load(str(g1_inspire.URDF_PATH)).spec.actuated_joint_names
    finger = {name: name[:2] in ("L_", "R_") for name in names}
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:  # no torque limits (the wrists' are 5 Nm)
            finger_joint = joint.name[:2] in ("L_", "R_")
            joint.armature = 0.01 if finger_joint else 0.1 if "wrist" in joint.name else 1.0
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    actuators = []
    for name in names:
        kp = 30.0 if finger[name] else 500.0
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.gaintype, actuator.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        actuator.gainprm[0], actuator.biasprm[1] = kp, -kp
        actuators.append(actuator)

    # --- world: a checker floor, the room's fixed parts (faded; near the objects' paths they collide), the objects ---
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300)  # fmt: skip
    material = spec.add_material(name="grid", texrepeat=[5, 5], reflectance=0.1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid",
                            contype=1, conaffinity=1)  # fmt: skip
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.6, 0.6, 0.6])  # fmt: skip
    num_dofs = len(names)
    T_world_object = qpos[:, 7 + num_dofs :].reshape(len(qpos), -1, 7)
    path = T_world_object[:, :, :3].reshape(-1, 3)
    room = clip.scene
    for i in range(len(room.names) if room is not None else 0):
        mesh, T = room.meshes[i], room.T_world_part[i]
        if np.ptp(T[:, :3], axis=0).max() > 0.02:  # moved (mocap's furniture jitters by millimetres)
            continue
        body = spec.worldbody.add_body(name=f"room_{i}", pos=T[0, :3], quat=T[0, 3:])
        spec.add_mesh(name=f"room_{i}_visual", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)  # fmt: skip
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"room_{i}_visual", contype=0, conaffinity=0,
                      density=0, rgba=[0.85, 0.75, 0.6, 0.25], group=1)  # fmt: skip
        world = mesh.vertices @ quaternion_to_matrix(T[0, 3:]).T + T[0, :3]
        low, high = world.min(0) - 0.3, world.max(0) + 0.3
        if not ((path > low) & (path < high)).all(1).any():
            continue  # far from the objects' paths: shown only
        for k, part in enumerate(_parts(mesh, 0.1, quaternion_to_matrix(T[0, 3:])[2])):
            spec.add_mesh(name=f"room_{i}_{k}", uservert=part.vertices.ravel(), userface=part.faces.ravel(),
                          maxhullvert=64, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)  # fmt: skip
            body.add_geom(name=f"room_{i}_{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"room_{i}_{k}",
                          contype=4, conaffinity=0, group=3, density=0)  # fmt: skip
    meshes = {
        str(track.object_name): track.object_mesh for track in clip.hands.values() if track.object_mesh is not None
    }
    for k, name in enumerate(clip.object_names):
        mesh = meshes[name]
        body = spec.worldbody.add_body(name=f"object_{k}")
        body.add_freejoint(name=f"object_{k}")
        spec.add_mesh(name=f"object_{k}_visual", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)  # fmt: skip
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"object_{k}_visual", contype=0, conaffinity=0,
                      density=0, rgba=[0.9, 0.5, 0.15, 1], group=1)  # fmt: skip
        for j, part in enumerate(_parts(mesh, 0.04, quaternion_to_matrix(T_world_object[0, k, 3:])[2])):
            spec.add_mesh(name=f"object_{k}_{j}", uservert=part.vertices.ravel(), userface=part.faces.ravel(),
                          maxhullvert=64, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)  # fmt: skip
            body.add_geom(name=f"object_{k}_{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"object_{k}_{j}",
                          density=300.0, contype=1, conaffinity=7, group=3, friction=[FRICTION, 0.005, 0.0001])  # fmt: skip
    model = spec.compile()
    for actuator in actuators:  # critically damped: kv = 2 sqrt(kp inertia)
        dof = model.jnt_dofadr[model.joint(actuator.target).id]
        actuator.biasprm[2] = -2 * np.sqrt(actuator.gainprm[0] * model.dof_M0[dof])

    # --- reference: the retarget, mimic joints by their polynomials, continuous quaternions, 10 ms steps ---
    reference = np.zeros((len(qpos), model.nq))
    reference[:, :7] = qpos[:, :7]
    reference[:, [model.jnt_qposadr[model.joint(name).id] for name in names]] = qpos[:, 7 : 7 + num_dofs]
    for e in range(model.neq):
        c, j1, j2 = model.eq_data[e], model.eq_obj1id[e], model.eq_obj2id[e]
        x = reference[:, model.jnt_qposadr[j2]]
        reference[:, model.jnt_qposadr[j1]] = c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4
    joints = [model.joint(f"object_{k}").id for k in range(len(clip.object_names))]
    free = [0] + [model.jnt_qposadr[j] for j in joints]
    for k, adr in enumerate(free[1:]):
        reference[:, adr : adr + 7] = T_world_object[:, k]
    for adr in free:
        quat = reference[:, adr + 3 : adr + 7]
        for t in range(1, len(quat)):
            quat[t] *= np.sign(quat[t] @ quat[t - 1]) or 1.0
    steps = np.arange(0, len(reference) - 1 + 1e-9, clip.fps * DT)
    reference = np.stack([np.interp(steps, np.arange(len(reference)), c) for c in reference.T], 1)
    for adr in free:
        reference[:, adr + 3 : adr + 7] /= np.linalg.norm(reference[:, adr + 3 : adr + 7], axis=1, keepdims=True)

    # --- floor under the first frame's soles; the room lowered by the objects' sink into it; the pelvis lifted ---
    sim = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": reference[0]})
    sim.forward()
    soles = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
             and "ankle_roll" in model.body(model.geom_bodyid[g]).name]  # fmt: skip
    floor = float((sim.data.geom_xpos.numpy()[0, soles, 2] - model.geom_size[soles, 0]).min())
    spec.geom("floor").pos = [0, 0, floor]
    objects = {model.body(f"object_{k}").id for k in range(len(clip.object_names))}
    in_room = [model.body(model.geom_bodyid[g]).name.startswith("room_") for g in range(model.ngeom)]
    contacts = sim.contacts()
    sink = [d for (g1, g2), d in zip(contacts["geom"], contacts["dist"])
            if (model.geom_bodyid[g1] in objects and in_room[g2]) or (model.geom_bodyid[g2] in objects and in_room[g1])]  # fmt: skip
    drop = -min(sink) + 0.002 if sink else 0.0
    for body in spec.bodies:
        if body.name.startswith("room_"):
            body.pos = [body.pos[0], body.pos[1], body.pos[2] - drop]
    # slabs where no table was captured (HIMO): under each object above the floor at the start, at the end if still
    for k, name in enumerate(clip.object_names):
        for end, rows in (("start", slice(0, 10)), ("end", slice(-10, None))):
            T = T_world_object[rows, k]
            world = meshes[name].vertices @ quaternion_to_matrix(T[0, 3:]).T + T[0, :3]
            low, high = world.min(0), world.max(0)
            if (end == "end" and np.ptp(T[:, :3], axis=0).max() > 0.01) or low[2] - floor < 0.03:
                continue  # carried at the end, or on the floor
            spec.worldbody.add_geom(name=f"support_{k}_{end}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[*(high[:2] - low[:2]) / 2 + 0.02, 0.01], pos=[*(high[:2] + low[:2]) / 2,
                                    low[2] - 0.011], contype=4, conaffinity=0, rgba=[0.85, 0.75, 0.6, 0.25])  # fmt: skip
    deficit = np.zeros(len(reference))
    for t in range(len(reference)):
        sim.data.qpos.assign(reference[t][None])
        sim.kinematics()
        deficit[t] = max(
            0.0, floor - float((sim.data.geom_xpos.numpy()[0, soles, 2] - model.geom_size[soles, 0]).min())
        )
    w = 15  # a 0.3 s window's most, smoothed
    deficit = np.array([deficit[max(0, t - w) : t + w + 1].max() for t in range(len(reference))])
    reference[:, 2] += np.convolve(np.pad(deficit, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")

    # --- velocities (free joints: world linear, body angular, as MuJoCo's) and weights ---
    qvel = np.zeros((len(reference), model.nv))
    for j in range(model.njnt):
        q, v = model.jnt_qposadr[j], model.jnt_dofadr[j]
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            qvel[:-1, v : v + 3] = np.diff(reference[:, q : q + 3], axis=0) / DT
            quat = reference[:, q + 3 : q + 7]
            delta = quaternion_multiply(quaternion_invert(quat[:-1]), quat[1:])
            qvel[:-1, v + 3 : v + 6] = quaternion_to_axis_angle(delta) / DT
        else:
            qvel[:-1, v] = np.diff(reference[:, q]) / DT
    qvel[-1] = qvel[-2]
    weight = np.ones(model.nv)
    weight[:3] = 10.0  # the pelvis's position; the body's joints 1, the fingers' 0.1, the objects' 10 and 3.3
    for j in range(model.njnt):
        if model.joint(j).name[:2] in ("L_", "R_"):
            weight[model.jnt_dofadr[j]] = 0.1
    for dof in model.jnt_dofadr[joints]:
        weight[dof : dof + 6] = [10.0] * 3 + [10.0 / 3] * 3
    return spec, {"qpos": reference, "qvel": qvel, "weight": weight, "steps": len(reference) - 1}


__all__ = ["DT", "physics_scene", "robot_spec"]
