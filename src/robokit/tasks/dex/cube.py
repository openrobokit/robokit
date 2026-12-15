# pyright: reportArgumentType=false
"""Cube: a palm-up hand turns a cube in hand toward a goal; `CUBE` is its config, Wuji Hand 2.2's by default."""

import functools
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.costs import ControlCost, SensorCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver, build_sim, mjcf_scene


@dataclass(frozen=True)
class Start:
    """A hand's start: its root's pose, joints and commands, the cube's half width, mass and pose, and its overrides."""

    pos: Tuple[float, ...]
    quat: Tuple[float, ...]
    q: Tuple[float, ...]
    ctrl: Tuple[float, ...]
    half: float  # m
    mass: float  # kg
    cube_pos: Tuple[float, ...]
    cube_quat: Tuple[float, ...]
    coupled: Tuple[Tuple[str, str], ...] = ()
    """Joints that follow another at 0.7 of its angle, their commands dropped."""
    damping: float = 1.0
    """The servos' damping, times their real one."""
    timestep: float = 0.005  # s; the env's `dt`


FACES = [([1, 0, 0], (220, 40, 40)), ([-1, 0, 0], (245, 140, 30)), ([0, 1, 0], (40, 170, 80)),
         ([0, -1, 0], (40, 100, 220)), ([0, 0, 1], (245, 245, 245)), ([0, 0, -1], (245, 215, 40))]  # fmt: skip
CUPPED = (0.8, 0.0, 0.8, 0.8) * 3 + (0.8, 0.8, 0.8, 0.0)  # LEAP's rest: index, middle, ring (mcp, rot, pip, dip), thumb
STARTS = {
    "wuji": Start(  # palm normal +y to world +z, fingers -z to +x; a 5.5 cm, 50 g cube settled round by the fingers
        (0, 0, 0.5), (-0.5, -0.5, 0.5, 0.5),
        (0.1323, -1.1366, 1.1103, 1.1261, 0.5087, -0.1223, 0.8138, 0.5697, 0.5484, -0.0178, 1.0374, 0.7264, 0.4018,
         -0.0639, 0.5755, 0.4028, 0.4431, 0.0927, 0.3608, 0.2524),
        (0.1886, -1.1457, 1.0919, 1.1201, 0.5781, -0.1243, 0.8197, 0.6191, -0.0173, 1.0349, 0.4888, -0.0593, 0.5915,
         0.511, 0.097, 0.3807),  # the commands that keep it there, a little deeper: they squeeze
        0.0275, 0.05, (0.0874, -0.0074, 0.539), (0.8336, 0.0267, 0.0519, 0.5493),
        coupled=tuple((f"r_{f}_dip", f"r_{f}_pip") for f in ("index_finger", "middle_finger", "ring_finger", "pinky")),
        damping=2.0,  # calmer fingers; with DIP following PIP as in a person's, the tuned Wuji cube's
    ),
    "leap": Start(  # leap_cube's own setup, kept so the old task loses nothing: Menagerie's palm, a 7 cm cube over it
        (0.124, -0.0305, -0.06045), (0, 1, 0, -0.175), CUPPED, CUPPED, 0.035, 0.108, (0.11, 0, 0.1), (1, 0, 0, 0),
        timestep=0.01,
    ),
}  # fmt: skip


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "sharpa": ((-0.008149413631502359, 0.009691287853996285, 0.48733915435942815), (-0.007344092915008201, 0.6846770455978051, 0.03682617536711013, 0.7278785890095599), (0.28927388310297697, -0.3491, 1.0937332828673796, -0.254765514663885, 0.7419013909517815, 0.49078981269972044, -0.32047860566400455, 0.5307612664740162, 0.3848712394091507, 0.3201650125770142, -0.29535836655488146, 0.8820869426701039, 0.680907332262942, 0.7606199876289603, -0.14414362765145067, 0.0, 0.0, 0.0, 0.7742644644212626, -0.23448799000757553, 0.0, 0.0)),
    "xhand": ((-0.009879459314722585, -0.0078644301295374, 0.48182019760249245), (0.4741336483211454, 0.5821544386999434, -0.4588415242636867, -0.4751399253304346), (0.9966956379385812, 0.3697884742169612, 1.5494055700241212, 0.12020345543869364, 0.7238204463456253, 0.599801050424833, 0.4983850637375368, 1.2774890154095573, 0.6070874166274773, 0.0168357064377741, 0.47887449303834295, 0.23328836747185555)),
}  # fmt: skip
"""Wuji's start grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _start(hand: str) -> Start:
    """`STARTS[hand]`, else Wuji's grasp moved to `hand` (`MOVED`), its knuckles' commands 0.05 rad deeper.

    Example:
        >>> _start("wuji").half, len(_start("leap").q)
        (0.0275, 16)
    """
    if hand in STARTS:
        return STARTS[hand]
    wuji, h = STARTS["wuji"], end_effectors.hand_module(hand)
    pos, quat, q = (np.array(x) for x in MOVED[hand])
    model = end_effectors.dex_spec(h).compile()
    flex = [model.joint(h.DEX_FLEX_RIGHT[f]).id for f in end_effectors.fingers(h)]
    ctrl = np.clip([q[model.jnt_qposadr[j]] + 0.05 * (j in flex) for j in model.actuator_trnid[:, 0]],
                   *model.actuator_ctrlrange.T)  # fmt: skip
    return Start(tuple(pos), tuple(quat), tuple(q), tuple(ctrl), wuji.half, wuji.mass, wuji.cube_pos, wuji.cube_quat)


def build_spec(hand: str = "wuji") -> mujoco.MjSpec:
    """The hand palm-up 0.5 m high, friction 1 and stiff, the cube in it (its `Start`); LEAP: leap_cube's."""
    s = _start(hand)
    if hand == "leap":  # leap_cube's own setup, kept so the old task loses nothing: Menagerie's LEAP, its servos
        from robot_descriptions import leap_hand_mj_description  # pyright: ignore[reportMissingImports]

        scene = mujoco.MjSpec.from_file(leap_hand_mj_description.MJCF_PATH)
        for mesh in scene.meshes:  # absolute mesh paths, so the viewer's copy finds them
            mesh.file = f"{leap_hand_mj_description.PACKAGE_PATH}/{scene.meshdir}/{mesh.file}"
        scene.meshdir = ""
        o = scene.option
        o.timestep, o.iterations, o.ls_iterations, o.impratio = s.timestep, 4, 10, 0.1
        o.cone, o.disableflags = mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        scene.body("palm").pos, scene.body("palm").quat = s.pos, s.quat
        for geom in scene.geoms:  # the hand touches itself, stiffly, and the cube (contype 4, conaffinity 1) 2 mm out
            if geom.conaffinity:
                geom.contype, geom.conaffinity, geom.margin = 4, 5, 0.002
            geom.friction = [0.2, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.02, 1.0], [0.99, 0.999, 0.0005]
            if geom.name.endswith("_tip"):  # the tip mesh stays as a visual; a capsule touches
                thumb = geom.name == "th_tip"
                geom.parent.add_geom(meshname=geom.meshname, material=geom.material, contype=0, conaffinity=0, group=1,
                                     density=0, type=mujoco.mjtGeom.mjGEOM_MESH)  # fmt: skip
                geom.type, geom.meshname, geom.size[:2] = mujoco.mjtGeom.mjGEOM_CAPSULE, "", [0.012, 0.008]
                geom.friction = [0.7, 0.05, 2e-4]
                geom.pos, geom.quat = [0, -0.04, -0.015] if thumb else [0, -0.03, 0.015], [0.717, 0.717, 0, 0]
        for joint in scene.joints:
            joint.damping[0], joint.armature, joint.frictionloss = 0.05, 0.001, 0.0
        for actuator in scene.actuators:  # kp 0.2, kv 0.01, |force| <= 1
            actuator.gainprm[0], actuator.biasprm[:3], actuator.forcerange = 0.2, [0, -0.2, -0.01], [-1, 1]
            actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        scene.worldbody.add_site(name="grasp", pos=[0.11, 0, 0.03])  # where the cube should stay
        cube = scene.worldbody.add_body(name="cube", pos=s.cube_pos)
        cube.add_freejoint(name="cube")
        cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s.half] * 3, mass=s.mass,
                      friction=[0.3, 0.05, 0.01], contype=1, conaffinity=2, solref=[0.01, 1.5],
                      solimp=[0.0, 0.95, 0.001, 0.5, 2], rgba=[0.9, 0.5, 0.1, 1], gap=0.002)  # fmt: skip
        for axis, color in FACES:
            cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=np.where(axis, 5e-4, s.half),
                          pos=(s.half - 5e-4) * np.array(axis), contype=0, conaffinity=0, group=1, density=0,
                          rgba=[*np.array(color) / 255, 1])  # fmt: skip
        scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, -0.25], contype=2)
        scene.add_sensor(name="position", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_BODY,
                         objname="cube", reftype=mujoco.mjtObj.mjOBJ_SITE, refname="grasp")  # fmt: skip
        scene.add_sensor(name="quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                         objname="cube")  # fmt: skip
        return scene
    h = end_effectors.hand_module(hand)
    scene = end_effectors.dex_spec(h)
    scene.option.timestep = s.timestep
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # the fingers are light; implicit damping holds
    root = scene.body(h.DEX_ROOT_RIGHT)
    root.pos, root.quat = s.pos, s.quat
    for geom in scene.geoms:
        if geom.contype or geom.conaffinity:
            geom.friction = [1.0, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.01, 1.0], [0.99, 0.999, 0.001]
    cube = scene.worldbody.add_body(name="cube", pos=s.cube_pos, quat=s.cube_quat)
    cube.add_freejoint()
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s.half] * 3, mass=s.mass,
                  friction=[1.0, 0.005, 1e-4], condim=4, rgba=[0.9, 0.5, 0.1, 1])  # fmt: skip
    for axis, color in FACES:  # a coloured plate on each face
        cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=np.where(axis, 5e-4, s.half),
                      pos=(s.half - 5e-4) * np.array(axis), contype=0, conaffinity=0, group=1, density=0,
                      rgba=[*np.array(color) / 255, 1])  # fmt: skip
    body = mujoco.mjtObj.mjOBJ_XBODY
    scene.add_sensor(name="pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=body, objname="cube")
    scene.add_sensor(name="quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=body, objname="cube")
    for follower, leader in s.coupled:
        scene.delete(next(actuator for actuator in scene.actuators if actuator.target == follower))
        coupling = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                                      name1=follower, name2=leader)  # fmt: skip
        coupling.data[1] = 0.7  # the data length differs across MuJoCo versions
    for actuator in scene.actuators:  # each servo's speed, for the plan's cost
        actuator.biasprm[2] *= s.damping
        scene.add_sensor(name=actuator.name, type=mujoco.mjtSensor.mjSENS_ACTUATORVEL,
                         objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=actuator.name)  # fmt: skip
    return scene


def build_scene(hand: str = "wuji") -> Scene:
    """The cube settled in the hand for 1 s (LEAP: dropped in); the MJCF names `hand` by its index (`cube/hand`)."""
    s, spec = _start(hand), build_spec(hand)
    spec.add_numeric(name="cube/hand", data=[end_effectors.NAMES.index(hand)])
    model = spec.compile()
    n = len(s.q)  # the hand's joints come first
    state = {"qpos": np.r_[s.q, model.qpos0[n:]], "ctrl": np.array(s.ctrl)}
    if hand == "leap":  # leap_cube's own setup, kept so the old task loses nothing: cupped at rest
        return Scene(model, data=state, nconmax=64, njmax=512)
    probe = build_sim(model, "mujoco", 1, cpu_state=True, data=state)
    for _ in range(round(1.0 / s.timestep)):
        probe.step()
    return Scene(model, data=probe.state(), nconmax=96, njmax=600)


class Costs(Component):
    """The cube's goal, which the caller sets, the hold the action offsets, and the costs on them (`cube/hand`)."""

    def __init__(self, env: Env):
        model = env.sim.mjm
        hand = end_effectors.NAMES[int(model.numeric("cube/hand").data[0])]
        self.start = _start(hand)
        """The hand's start: `STARTS[hand]`, else Wuji's moved to it."""
        self.ctrl_ref = np.array(self.start.ctrl)[None]
        """The action's reference `(1, nu)`: the hold."""
        self.speed: Optional[SensorCost] = None
        """None on LEAP, whose leap_cube setup has only the two costs below."""
        self.grasp: Optional[ControlCost] = None
        """None on LEAP."""
        if hand == "leap":  # leap_cube's two costs
            self.goal = wp.zeros((1, 1, model.nsensordata), dtype=float)
            """The cube's held centre and goal quaternion `(1, 1, nsensordata)`, set in place."""
            self.quat = SensorCost(self.goal, {"quat": 0.05}, residual="quaternion", freeze_reference=True)
            self.pos = SensorCost(self.goal, {"position": 50.0}, freeze_reference=True)
            return
        n, pos = len(self.start.q), model.sensor("pos").adr[0]
        ref = np.zeros((1, 1, model.nsensordata), np.float32)
        ref[0, 0, pos : pos + 3] = env.sim.data.torch.qpos[0, n : n + 3].cpu().numpy()  # where the cube settled
        self.goal = wp.array(ref, dtype=float)
        speeds = {model.actuator(i).name: 0.03 for i in range(model.nu)}  # their references are 0
        self.quat = SensorCost(self.goal, {"quat": 5.0}, residual="quaternion", freeze_reference=True)
        self.pos = SensorCost(self.goal, {"pos": 5000.0}, freeze_reference=True)
        self.speed = SensorCost(self.goal, speeds, freeze_reference=True)
        self.grasp = ControlCost(0.02, self.ctrl_ref)


CUBE = EnvConfig(
    num_envs=1,
    dt=0.005,
    scene=build_scene,  # another hand: `Build(build_scene, hand=hand)`
    devices={"hand": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="hand"),  # offsets from the hold
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "costs": Costs,
        "action": Use(mdp.ReferenceTarget, ref="costs.ctrl_ref"),
        "quat": Use(mdp.CostReward, term="costs.quat"),
        "pos": Use(mdp.CostReward, term="costs.pos"),
        "speed": Use(mdp.CostReward, term="costs.speed"),
        "grasp": Use(mdp.CostReward, term="costs.grasp"),
    },
    rewards={  # hold the cube's centre, turn it to the goal, keep the fingers near the grasp and slow
        "quat": Reward(mdp.CostReward.cost, weight=-1.0),
        "pos": Reward(mdp.CostReward.cost, weight=-1.0),
        "speed": Reward(mdp.CostReward.cost, weight=-1.0),
        "grasp": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
