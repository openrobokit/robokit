# pyright: reportArgumentType=false
"""HOI tracking: each instance's hands and objects track a kinematic reference in its own scene; `HOI_TRACKING`."""

import os
from dataclasses import replace
from typing import Any, Dict, Optional, Sequence

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.costs import StateCost
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import MjWarpConfig, Sim, SimDriver
from robokit.xform import numpy as xform


def _held(references: Sequence[Dict[str, Any]], key: str, dt: float) -> np.ndarray:
    """Each reference's `key` rows `(K, T, n)` `dt` apart, linear between its own (`"dt"` apart), held at its last."""
    rows = []
    for r in references:
        x = np.asarray(r[key] if key in r else np.zeros((len(r["qpos"]), 0)), float)
        t = np.arange(0, len(x) - 1 + 1e-9, dt / r.get("dt", dt))
        rows.append(np.array([np.interp(t, np.arange(len(x)), c) for c in x.T]).T.reshape(len(t), x.shape[1]))
    n = max(len(x) for x in rows)
    return np.stack([np.concatenate([x, x[-1:].repeat(n - len(x), 0)]) for x in rows])


def _articulated(reference: Dict[str, Any], joints: Sequence[Dict[str, Any]], n: int) -> Dict[str, Any]:
    """`reference` in its scene's states: its `n` objects' poses after the hands, each jointed part's as its angle."""
    if not joints:
        return reference
    rows = np.asarray(reference["qpos"], float)
    poses = rows[:, rows.shape[1] - 7 * n :].reshape(len(rows), n, 7)
    columns = [rows[:, : rows.shape[1] - 7 * n]]
    for k in sorted(set(range(n)) - {h["part"] for h in joints}):  # the scene's order: each base, then its parts
        columns.append(poses[:, k])
        for h in sorted((h for h in joints if h["base"] == k), key=lambda h: h["part"]):
            axis = (h["points"][1] - h["points"][0]) / np.linalg.norm(h["points"][1] - h["points"][0])
            turn = xform.quaternion_multiply(xform.quaternion_invert(poses[:, k, 3:]), poses[:, h["part"], 3:])
            turn = xform.quaternion_multiply(xform.quaternion_invert(h["rest"][3:]), turn)  # from its rest
            columns.append(np.unwrap(xform.quaternion_to_axis_angle(turn) @ axis)[:, None])
    return {**reference, "qpos": np.concatenate(columns, 1)}


class _Start:
    """A `Scene` setup: each instance's worlds at its reference's first state, as `Scene` splits them."""

    def __init__(self, references: Sequence[Dict[str, Any]]):
        self.references = references

    def __call__(self, sim: Sim):
        counts = np.bincount(np.arange(sim.nworld) % len(self.references))
        for key in ("qpos", "qvel") if "qvel" in self.references[0] else ("qpos",):
            getattr(sim.data, key).assign(np.repeat([np.asarray(r[key])[0] for r in self.references], counts, 0))


def build_scene(
    scenes: Sequence[Any] = (),
    references: Sequence[Dict[str, Any]] = (),
    objects: Sequence[Sequence[Any]] = (),
    up: Sequence[float] = (0.0, 0.0, 1.0),
    floor: bool = True,
    tables: Sequence[Optional[Dict[str, Any]]] = (),
    articulation: Sequence[Sequence[Dict[str, Any]]] = (),
    solver: Optional[str] = None,
    nconmax: int = 120,
    timestep: Optional[float] = None,
    wrist: Optional[Dict[str, float]] = None,
) -> Scene:
    """Scene `k` with objects `k` free on a floor, in instance `k`'s worlds, starting at reference `k`'s first row.

    Args:
        scenes: Each instance's `MjSpec` or MJCF path: a whole scene, or hands on their base joints (`PHYSICS_MJCF_*`).
        references: Each instance's `qpos` `(T, nq)` `dt` apart (default the step); optional `qvel`, `weight` (nv,).
        objects: Each instance's object meshes (`trimesh.Trimesh`), free in 10 cm cells' hulls; their states end `qpos`.
        up: The world's up: gravity's and the floor's, under the objects' lowest reference states.
        floor: A floor (a table's top); False: none, the objects held in the air.
        tables: Each instance's table, as datasets give it (`arctic.table`): a box under its objects, the floor lower.
        articulation: Each instance's jointed parts, as datasets give them (`arctic.articulation`); (): all free.
        solver: The scenes' solver, e.g. "newton" for the planner's rollouts; None: each scene's own.
        nconmax: Contacts a world.
        timestep: The scenes' physics step, s; None: each scene's own.
        wrist: Base servos (`kp`, `kv`, `kp_rot`, `kv_rot`), carriage (`mass`, `inertia`), hands gravcomp; None: own.
    """
    import trimesh

    specs = [s.copy() if isinstance(s, mujoco.MjSpec) else mujoco.MjSpec.from_file(str(s)) for s in scenes]
    normal = np.asarray(up, float)
    starts, empty = [], [()] * len(specs)  # each instance's reference in its scene's states
    for spec, meshes, reference, joints, table in zip(
        specs, objects or empty, references, articulation or empty, tables or [None] * len(specs)
    ):
        starts.append(_articulated(reference, joints, len(meshes)))
        spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)  # absolute: its XML (`to_xml`) loads anywhere
        spec.texturedir = os.path.join(spec.modelfiledir, spec.texturedir)
        o = spec.option  # every scene SPIDER's: implicit-fast steps, 20 solver and 50 line-search iterations
        o.iterations, o.ls_iterations, o.integrator = 20, 50, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if solver is not None:
            spec.option.solver = getattr(mujoco.mjtSolver, f"mjSOL_{solver.upper()}")
        if timestep is not None:
            o.timestep = timestep
        if wrist is not None:  # each base: its servos, a carriage's mass, and its hand weightless as on a gravcomp arm
            for act in spec.actuators:
                if act.target.endswith(("_pos_x", "_pos_y", "_pos_z", "_rot_x", "_rot_y", "_rot_z")):
                    kp, kv = (wrist["kp_rot"], wrist["kv_rot"]) if "_rot_" in act.target else (wrist["kp"], wrist["kv"])
                    act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
            bases = [j.parent for j in spec.joints if j.name.endswith("_pos_x")]
            for base in bases:
                base.mass, base.inertia, base.explicitinertial = wrist["mass"], [wrist["inertia"]] * 3, True
            for body in spec.bodies:
                up_to = body
                while up_to is not None and up_to not in bases and up_to != spec.worldbody:
                    up_to = up_to.parent
                if up_to in bases:
                    body.gravcomp = 1.0
        if not meshes:
            continue
        rows = np.asarray(reference["qpos"])
        poses = rows[:, rows.shape[1] - 7 * len(meshes) :].reshape(len(rows), -1, 7)
        lows = [  # the lowest each object goes (a mesh's lowest point is its hull's): no floor cuts their path
            (np.einsum("tij,vj->tvi", xform.quaternion_to_matrix(poses[:, k, 3:]), m.convex_hull.vertices)
             + poses[:, k, None, :3]).dot(normal).min() for k, m in enumerate(meshes)
        ]  # fmt: skip
        low = min(lows) if table is None else np.dot(table["pos"], normal) + np.dot(table["size"], np.abs(normal))
        quat = xform.matrix_to_quaternion(xform.rotation_between_vectors(np.array([0.0, 0.0, 1.0]), normal))  # z: up
        spec.option.gravity = -9.81 * normal
        if table is not None:  # its top where its objects start; its floor lower
            spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=table["pos"], size=table["size"],
                                    contype=0, conaffinity=1)  # fmt: skip
        if floor:
            height = low if table is None else table["floor"]
            spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                                    pos=height * normal, quat=quat, contype=0, conaffinity=1)  # fmt: skip
        jointed, mass, bodies = {h["part"]: h for h in joints}, {}, {}
        for h in joints:
            if h["mass"] is not None:
                mass[h["base"]], mass[h["part"]] = h["mass"]
        for k in sorted(range(len(meshes)), key=lambda k: k in jointed):  # everything collides: hands, floor, objects
            h, mesh = jointed.get(k), meshes[k]
            if h is None:
                body = spec.worldbody.add_body(name=f"object_{k}")
                body.add_freejoint(name=f"object_{k}")
            else:  # a part on its base at its rest pose, turning about its points' axis, as DexRetargetBench's
                body = bodies[h["base"]].add_body(name=f"object_{k}", pos=h["rest"][:3], quat=h["rest"][3:])
                axis = body.add_joint(name=f"object_{k}", type=mujoco.mjtJoint.mjJNT_HINGE, pos=h["points"][0],
                                      axis=h["points"][1] - h["points"][0], frictionloss=h["friction"],
                                      damping=h["damping"])  # fmt: skip
                if h["range"] is not None:
                    axis.range = np.degrees(h["range"]) if spec.compiler.degree else h["range"]  # its MJCF's unit
                    axis.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                if h["impedance"] is not None:
                    axis.solimp_friction = h["impedance"]
            bodies[k] = body
            _, cell = np.unique(np.floor(mesh.vertices / 0.1).astype(int), axis=0, return_inverse=True)
            cells = [np.unique(mesh.vertices[cell.ravel() == i], axis=0) for i in range(cell.max() + 1)]
            parts = [trimesh.Trimesh(v).convex_hull for v in cells if len(v) >= 20]  # SPIDER's (decompose_fast.py)
            hulls = [p for p in parts if p.volume > 1e-7] or [mesh.convex_hull]  # flat: no mass
            density = mass[k] / sum(p.volume for p in hulls) if k in mass else 300.0  # its mass where given
            for j, part in enumerate(hulls):
                name = f"object_{k}" if j == 0 else f"object_{k}_{j}"
                spec.add_mesh(name=name, uservert=part.vertices.ravel(), userface=part.faces.ravel(), maxhullvert=64,
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)  # fmt: skip
                body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, density=density,
                              contype=1, conaffinity=1)  # fmt: skip
        for k in sorted(set(range(len(meshes))) - set(jointed)):  # held still over no counter the scene has: welded
            moved = np.linalg.norm(poses[:, k, :3] - poses[0, k, :3], axis=1).max()
            still = moved < 0.01 and np.abs(poses[:, k, 3:] @ poses[0, k, 3:]).min() > 0.999
            if still and (not floor or lows[k] > low + 0.01):
                spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world",
                                  name2=f"object_{k}", data=[0, 0, 0, *poses[0, k], 1, 0])  # fmt: skip
    return Scene(specs, setup=_Start(starts), nconmax=nconmax, njmax=500, nccdmax=16)


class Reference(Component):
    """The scenes' references, their actuated joints the action's, and `track`: the cost of following them."""

    def __init__(self, env: Env):
        model = env.sim.mjm
        references = env.scene.setup.references  # pyright: ignore[reportOptionalMemberAccess, reportFunctionMemberAccess]
        qpos, qvel = _held(references, "qpos", env.dt), _held(references, "qvel", env.dt)
        parent, moving = model.body_parentid, model.body_dofnum > 0  # moving: a joint in the body's subtree
        for b in range(model.nbody - 1, 0, -1):  # children come after their parents
            moving[parent[b]] |= moving[b]
        branching = np.bincount(parent[1:][moving[1:]], minlength=model.nbody) > 1  # two moving children or more
        for b in range(model.nbody - 1, 0, -1):  # above a branching body: a wrist's
            branching[parent[b]] |= branching[b]
        # SPIDER's weights: objects 1, 0.3; wrists 1, 0.3; fingers 0.03; smoothed: fingers 0.1 s, wrist turns 0.25 s
        weight, sigma, free = np.zeros(model.nv), np.zeros(model.nq), mujoco.mjtJoint.mjJNT_FREE
        for j in range(model.njnt):
            adr, a, kind = model.jnt_dofadr[j], model.jnt_qposadr[j], model.jnt_type[j]
            slide, wrist = kind == mujoco.mjtJoint.mjJNT_SLIDE, branching[model.jnt_bodyid[j]]
            if kind == free:
                weight[adr : adr + 6] = [1.0] * 3 + [0.3] * 3
                qpos[..., a + 3 : a + 7] /= np.linalg.norm(qpos[..., a + 3 : a + 7], axis=-1, keepdims=True)
            else:
                weight[adr] = (1.0 if slide else 0.3) if wrist else 0.03
                sigma[a] = (0.0 if slide else 0.25) if wrist else 0.1
        if "weight" in references[0]:  # the first reference's own weights, for all, its states as given (full body's)
            weight, sigma = references[0]["weight"], 0 * sigma
        r = int(0.6 / env.dt)  # Gaussians, their ends' positions and rates kept (odd reflections)
        for c in np.flatnonzero(sigma):
            kernel = np.exp(-0.5 * (np.arange(-r, r + 1) * env.dt / sigma[c]) ** 2)
            x = np.pad(qpos[..., c], ((0, 0), (r, r)), "reflect", reflect_type="odd")
            qpos[..., c] = [np.convolve(row, kernel / kernel.sum(), "valid") for row in x]
        if not qvel.shape[-1]:  # its rates: the joints', the objects' (turns in their own frames, as MuJoCo's)
            ahead, qvel = np.concatenate([qpos[:, 1:], qpos[:, -1:]], 1), np.zeros((*qpos.shape[:2], model.nv))
            for j in range(model.njnt):
                adr, a, n = model.jnt_dofadr[j], model.jnt_qposadr[j], 3 if model.jnt_type[j] == free else 1
                qvel[..., adr : adr + n] = (ahead - qpos)[..., a : a + n] / env.dt
                if model.jnt_type[j] == free:
                    turn = xform.quaternion_multiply(
                        xform.quaternion_invert(qpos[..., a + 3 : a + 7]), ahead[..., a + 3 : a + 7]
                    )
                    qvel[..., adr + 3 : adr + 6] = xform.quaternion_to_axis_angle(turn) / env.dt
        self.qpos_ref = qpos
        """Each instance's reference `(K, T, nq)` per sim step, held at its end, the hand's smoothed."""
        joint, kp, kv = model.actuator_trnid[:, 0], -model.actuator_biasprm[:, 1], -model.actuator_biasprm[:, 2]
        lag = np.divide(kv, kp, out=np.zeros(model.nu), where=kp > 0)  # a position servo trails by velocity x kv / kp
        self.ctrl_ref = qpos[..., model.jnt_qposadr[joint]] + lag * qvel[..., model.jnt_dofadr[joint]]
        """The action's reference `(K, T, nu)`: the actuated joints', a servo's led by its lag."""
        self.track = StateCost(qpos, qvel, weight, vel_weight=1e-4)
        """The hands' and objects' distance to the reference (`mdp.CostReward`)."""


HOI_TRACKING = EnvConfig(
    num_envs=1,  # one instance per scene: `num_envs=len(scenes)`
    dt=0.01,
    scene=build_scene,  # its scenes: `scene=Build(build_scene, scenes=specs, references=refs)`
    devices={"hand": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="hand"),  # offsets from each scene's reference
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "reference": Reference,
        "action": Use(mdp.ReferenceTarget, ref="reference.ctrl_ref"),
        "track": Use(mdp.CostReward, term="reference.track"),
    },
    rewards={"track": Reward(mdp.CostReward.cost, weight=-1.0)},
)

HOI_TRACKING_FAST = replace(HOI_TRACKING, physics=MjWarpConfig(iterations=8, ls_iterations=10))

COMPLIANT_SCENE = {  # DexRetargetBench's physics: 3.3 ms steps, its pose servos on a 2 kg gravity-compensated carriage
    "timestep": 1 / 300,
    "wrist": {"kp": 300.0, "kv": 62.4, "kp_rot": 20.0, "kv_rot": 4.07, "mass": 2.0, "inertia": 0.2},
}
HOI_TRACKING_COMPLIANT = replace(HOI_TRACKING, scene=Build(build_scene, **COMPLIANT_SCENE))
"""For `presets.hand_retargeting_fast`'s rollouts: 8 solver and 10 line-search iterations, not the scenes' 20 and 50."""
