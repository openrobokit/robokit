# pyright: reportArgumentType=false
"""Cap: a palm-down hand (`end_effectors.NAMES`; Sharpa by default) unscrews a bottle cap in 60 deg twists; `CAP`."""

import functools
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.costs import ContactCost, ControlCost, SensorCost, StateCost, SupportCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import Sim, SimDriver, build_sim, mjcf_scene
from robokit.xform.numpy import axis_angle_to_quaternion


@dataclass(frozen=True)
class Unscrew:
    """The episode the references cover, the cap's place and contact skin, the fingers, and the Sharpa's grasp."""

    steps: int = 3000  # 15 s at the 5 ms step
    horizon: int = 100  # the 0.5 s plan
    centre: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.205]))  # the cap's, the bottle below it
    skin: float = 0.001  # contact starts 1 mm out
    fingers: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")  # the first three twist the cap
    grasp: np.ndarray = field(default_factory=lambda: np.array([
        0.8408, 0.0874, 0.4856, -0.0684, 0.2538, 0.5119, -0.0032, 0.4689, 0.3745, 0.4867, -0.0119, 0.8655, 0.3462, 0.9,
        0.1, 1.1, 0.7, 0.1, 0.9, 0.2444, 1.1, 0.7]))  # thumb opposite index, middle  # fmt: skip


UNSCREW = Unscrew()


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "wuji": ((-0.08465566714671797, -0.10721033421326455, 0.28884817075624664), (0.3203206370582536, -0.3025832305144574, -0.6068798135647864, 0.6614642620532114), (0.9503171303345194, -0.22334308826990745, 0.09866900791157555, 0.02957860467767755, 0.6673168476155276, -0.007187945721360822, 0.4094342874902448, 0.2444041748690018, 0.785210912704548, -0.05742551332359932, 0.573415987416708, 0.33567904985951635, 1.071995726438547, 0.12927280821050313, 0.9503475499818359, 0.5166482884651646, 1.0425876227247355, 0.2919199687301537, 0.8521344556178283, 0.4895911685430132)),
    "xhand": ((-0.080250854485409, -0.11198146749818316, 0.2779056385529491), (0.2565069464024917, -0.30511148811428374, -0.6673504847179563, 0.6290902135740672), (0.8142924203919762, 1.1771127740939975, 0.13844715413573883, -0.046851135728607704, 0.9905016069322448, 0.2416633821652001, 0.9900473310532762, 0.7328078444598917, 1.5737213800036083, 1.0065204031713864, 1.71058718563118, 0.7934068072181204)),
    "leap": ((-0.07667433065870684, -0.10316492634311707, 0.30671300113336214), (0.6928278761089839, -0.23220056475959797, 0.6661695975265532, 0.14930003061938235), (0.031373487361573665, -0.8465669232395696, 1.0340185586696156, 0.7837281761272149, 0.5571802933314035, -0.7920984486266386, 0.10874646421048048, 1.3779641747058342, 1.1575418940109505, -0.9927408664490854, 0.051486012002674296, 1.3198317142020923, 0.7580287047353262, 0.3026691086008979, 1.0245114187455946, 0.23402015779261137)),
}  # fmt: skip
"""The Sharpa's grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _grasp(hand: str = "sharpa") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hand's root position, orientation and joints on the cap: the Sharpa's, else `MOVED`'s."""
    pos, quat, q = np.array([-0.0823, -0.1084, 0.2861]), np.array([0.6424, -0.2343, 0.6933, 0.2274]), UNSCREW.grasp
    if hand != "sharpa":
        pos, quat, q = (np.array(x) for x in MOVED[hand])
    return pos, quat, q


@functools.lru_cache(maxsize=None)
def _hold(hand: str = "sharpa") -> np.ndarray:
    """The commands: the thumb, index and middle flexed 0.1 rad onto the cap, the index and middle 0.05 rad apart."""
    h, q = end_effectors.hand_module(hand), _grasp(hand)[2]
    model, out = end_effectors.dex_spec(h).compile(), q.copy()
    sim = build_sim(model, "mujoco", 1, cpu_state=True)
    for f in UNSCREW.fingers[:3]:
        out[model.joint(h.DEX_FLEX_RIGHT[f]).qposadr[0]] += 0.1
    for f, other in [(f, o) for f, o in (("index", "middle"), ("middle", "index")) if f in h.DEX_ABD_RIGHT]:
        qpos, adr = (
            sim.data.qpos.numpy(),
            model.joint(h.DEX_ABD_RIGHT[f]).qposadr[0],
        )  # at rest, which way the joint parts the two
        sim.kinematics()
        a, b = (end_effectors.tip_positions(h, sim)[end_effectors.fingers(h).index(x)] for x in (f, other))
        qpos[0, adr] = 0.01
        sim.data.qpos.assign(qpos)
        sim.kinematics()
        c, d = (end_effectors.tip_positions(h, sim)[end_effectors.fingers(h).index(x)] for x in (f, other))
        qpos[0, adr] = 0.0
        sim.data.qpos.assign(qpos)
        out[adr] += 0.05 if np.linalg.norm(c - d) > np.linalg.norm(a - b) else -0.05
    return out


def build_spec(plan: bool = False, hand: str = "sharpa") -> mujoco.MjSpec:
    """The hand palm-down over a fixed 500 ml PET bottle; `plan`: only the fingers, cap and bottle collide."""
    h, (pos, quat, _) = end_effectors.hand_module(hand), _grasp(hand)
    scene = end_effectors.dex_spec(h)
    model, past = scene.compile(), {}  # each body at or past a tip (pads hang off some): that finger
    for b in range(1, model.nbody):
        name, parent = model.body(b).name, model.body(model.body_parentid[b]).name
        past[name] = next((f for f, (body, _) in h.DEX_TIPS_RIGHT.items() if body == name), past.get(parent, ""))
    scene.option.timestep = 0.005
    root = scene.body(h.DEX_ROOT_RIGHT)
    root.pos, root.quat = pos, quat
    for geom in scene.geoms:  # friction 1, stiff against itself; each tip's geoms named `<finger>_fingertip`
        if geom.contype or geom.conaffinity:
            geom.friction = [1.0, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.01, 1.0], [0.99, 0.999, 0.001]
            f = past.get(geom.parent.name, "")
            geom.name = f"{geom.name}_{f}_fingertip" if f and f"{f}_fingertip" not in geom.name else geom.name
    stiff = {"friction": [1.0, 0.005, 1e-4], "solref": [0.01, 1.0], "solimp": [0.99, 0.999, 0.001, 0.5, 2]}
    cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
    bottle = scene.worldbody.add_body(
        name="bottle", pos=UNSCREW.centre
    )  # its frame is the cap's centre, so tilts pivot there
    for name, radius, half, z in [("body", 0.0325, 0.085, -0.12), ("neck", 0.0125, 0.0145, -0.0205),
                                  ("ring", 0.0165, 0.001, -0.015)]:  # radius, half height, z; m  # fmt: skip
        bottle.add_geom(name=f"bottle_{name}", type=cylinder, size=[radius, half, 0], pos=[0, 0, z],
                        contype=2, conaffinity=1, margin=UNSCREW.skin, rgba=[0.75, 0.88, 0.95, 0.5], **stiff)  # fmt: skip
    # the 30 x 12 mm, 2.5 g cap of a 28 mm neck turns on a hinge with a cracked-open cap's 0.05 N m running torque
    cap = bottle.add_body(name="cap")
    cap.add_joint(name="lift", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    firm = [0.9999, 0.9999, 0.001, 0.5, 2]  # MuJoCo's default would let the light cap creep at 26 rad/s at 0.02 N m
    cap.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], frictionloss=0.05, damping=5e-4,
                  solref_friction=[0.01, 1.0], solimp_friction=firm, limited=True, range=[-0.05, 1e3],
                  solref_limit=[0.01, 1.0], solimp_limit=firm)  # seated, it cannot tighten further  # fmt: skip
    cap.add_geom(name="cap", type=cylinder, size=[0.015, 0.006, 0], mass=0.0025, contype=4, conaffinity=1,
                 margin=UNSCREW.skin, condim=4, rgba=[0.9, 0.2, 0.15, 1], **stiff)  # fmt: skip
    cap.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.013, 0.002, 5e-4], pos=[0, 0, 0.006], contype=0, conaffinity=0,
                 density=0, rgba=[1, 1, 1, 1])  # a stripe across the top shows the turn  # fmt: skip
    # a slide coupled to the hinge by the 3 mm thread pitch lifts the cap as it turns
    thread = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="turn", name2="lift")  # turn = 2 pi lift / pitch
    thread.data[1], thread.solref, thread.solimp[:3] = 2 * np.pi / 0.003, [0.01, 1.0], [0.99, 0.999, 0.001]
    for actuator in scene.actuators:  # twice the servos' damping, calmer fingers; their speeds, for the plan's cost
        actuator.biasprm[2] *= 2
        scene.add_sensor(name=actuator.name, type=mujoco.mjtSensor.mjSENS_ACTUATORVEL,
                         objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=actuator.name)  # fmt: skip
    for f in UNSCREW.fingers[:3]:  # where the thumb, index and middle tips are, for the plan's cost on their height
        scene.add_sensor(name=f, type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY,
                         objname=h.DEX_TIPS_RIGHT[f][0])  # fmt: skip
    scene.add_sensor(name="turn", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                     objname="turn")  # fmt: skip
    if plan:  # a capped solver
        scene.option.iterations, scene.option.ls_iterations = 8, 8
        fingers = {
            model.body(b).name for b in np.flatnonzero(end_effectors.finger_of(h, model) >= 0)
        }  # links and knuckles
        for geom in scene.geoms:
            if geom.parent.name not in fingers and not geom.name.startswith(("cap", "bottle")):
                geom.contype = geom.conaffinity = 0
    return scene


@functools.lru_cache(maxsize=None)
def _starts(
    seeds: int, seed0: int, hand: str = "sharpa"
) -> Tuple[List[mujoco.MjSpec], List[mujoco.MjSpec], List[mujoco.MjModel], List[Dict[str, np.ndarray]]]:
    """Each seed's scene and planning scene, its bottle moved 2 mm and tilted 5 deg, its model, and its 1 s settle."""
    scene, plan, q0 = build_spec(hand=hand), build_spec(plan=True, hand=hand), _grasp(hand)[2]
    for spec in (scene, plan):  # the starts, for the components
        spec.add_numeric(name="cap/starts", data=[seeds, seed0, end_effectors.NAMES.index(hand)])
    specs, plans, models, qs = [], [], [], []
    for b in range(seeds):  # 0.03 rad on the joints, 2 mm on the bottle's place and 5 deg of tilt about x and y
        rng = np.random.default_rng(seed0 + b)
        q, place = q0 + rng.uniform(-0.03, 0.03, len(q0)), UNSCREW.centre + rng.uniform(-0.002, 0.002, 3)
        quat = axis_angle_to_quaternion(np.array([*rng.uniform(-np.radians(5), np.radians(5), 2), 0.0]))
        for spec, out in ((scene.copy(), specs), (plan.copy(), plans)):
            spec.body("bottle").pos, spec.body("bottle").quat = place, quat
            out.append(spec)
        models.append(specs[-1].compile())
        qs.append(q)
    probe = build_sim(specs, "mujoco", [1] * seeds, nconmax=48, njmax=300)  # each seed a world, its bottle in place
    qpos, ctrl = probe.data.qpos.numpy(), probe.data.ctrl.numpy()
    qpos[:, : len(q0)], ctrl[:] = qs, _hold(hand) + np.array(qs) - q0  # the hand's joints come first
    probe.data.qpos.assign(qpos)
    probe.data.ctrl.assign(ctrl)
    for _ in range(200):
        probe.step()
    return specs, plans, models, [probe.state(b) for b in range(seeds)]


def _setup(sim: Sim):
    """Each seed's worlds from its start (`cap/starts`), as `Scene` splits them."""
    seeds, seed0, index = (int(x) for x in sim.mjm.numeric("cap/starts").data)
    states = _starts(seeds, seed0, end_effectors.NAMES[index])[3]
    counts = np.bincount(np.arange(sim.nworld) % seeds, minlength=seeds)
    for f in ("time", "qpos", "qvel", "act", "qacc_warmstart"):
        getattr(sim.data, f).assign(np.repeat(np.stack([s[f] for s in states]), counts, 0))


def build_scene(seeds: int = 1, seed0: int = 0, plan: bool = False, hand: str = "sharpa") -> Scene:
    """`seeds` starts, the worlds split over them; MJCF numeric `cap/starts`: seeds, seed0, hand."""
    specs, plans, _, _ = _starts(seeds, seed0, hand)
    return Scene(plans if plan else specs, setup=_setup, nconmax=48, njmax=300)  # each seed's bottle where it was put


class Costs(Component):
    """Each seed's start, the cap's reference the caller sets and the costs on it, for the scene's `cap/starts`."""

    def __init__(self, env: Env):
        seeds, seed0, index = (int(x) for x in env.sim.mjm.numeric("cap/starts").data)
        hand = end_effectors.NAMES[index]
        self.specs, _, self.models, self.states = _starts(seeds, seed0, hand)
        """Each seed's scene (its bottle moved 2 mm and tilted 5 deg), its model, its start after its 1 s settle."""
        model, h = self.models[0], end_effectors.hand_module(hand)
        self.sensor_ref = ref = wp.zeros((seeds, UNSCREW.steps + UNSCREW.horizon + 1, model.nsensordata), dtype=float)
        """The cap's turn and the twisting tips' heights `(seeds, T, nsensordata)`, set in place."""
        self.ctrl_ref = _hold(hand)[None]
        """The action's reference `(1, nu)`: the hold."""
        finger, solid = (
            end_effectors.finger_of(h, model),
            [geom for geom in self.specs[0].geoms if geom.contype or geom.conaffinity],
        )
        owned = [finger[model.body(geom.parent.name).id] >= 0 and "_fingertip" not in geom.name for geom in solid]
        links = [g.name for g, own in zip(solid, owned) if own or g.name.startswith("bottle")]  # the links, tips apart
        tips = [g.name for f in UNSCREW.fingers[:3] for g in solid if f"{f}_fingertip" in g.name]
        names = [f"{model.body(model.geom_bodyid[g]).name} {model.geom(g).name}"
                 for g in range(model.ngeom)]  # its body's name and its own  # fmt: skip
        of = {f: np.array([f"_{f}_" in name for name in names]) for f in UNSCREW.fingers}
        rest = of["index"] | of["middle"] | of["ring"] | of["pinky"]
        zeros = (np.zeros((1, model.nq)), np.zeros((1, model.nv)), np.zeros(model.nv))  # no pose cost, only touches
        apart = {"penetration_scale": 1e7, "margin": -0.002}  # any touch between the two groups costs
        self.turn = SensorCost(ref, {"turn": 60.0})
        self.speed = SensorCost(ref, {model.actuator(i).name: 0.1 for i in range(model.nu)})  # references are 0
        self.tips = SensorCost(ref, {f: [0, 0, 1e5] for f in UNSCREW.fingers[:3]}, hinge=1e5 * 0.003**2)  # 3 mm
        self.grasp = ControlCost(1.0, self.ctrl_ref)
        self.links = ContactCost(
            links, np.zeros((1, len(links), 2)), np.zeros((1, len(links))), penalty=20.0, margin=UNSCREW.skin
        )
        self.tip_touch = ContactCost(
            tips, np.zeros((1, len(tips), 2)), np.zeros((1, len(tips))), penalty=5.0, margin=UNSCREW.skin
        )
        self.thumb_apart = StateCost(*zeros, penetration_groups=(of["thumb"], rest), **apart)
        self.fingers_apart = StateCost(
            *zeros, penetration_groups=(of["index"] | of["ring"], of["middle"] | of["pinky"]), **apart
        )


SUPPORT = SupportCost("cap", [f"{f}_fingertip" for f in UNSCREW.fingers[:3]], 2, 5.0, UNSCREW.skin)
"""Two of the twisting tips on the cap."""


CAP = EnvConfig(
    num_envs=1,
    dt=0.005,
    scene=build_scene,  # more seeds, the planning model, another hand: `Build(build_scene, seeds=..., hand=...)`
    devices={"hand": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="hand"),  # offsets from the hold
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "costs": Costs,
        "action": Use(mdp.ReferenceTarget, ref="costs.ctrl_ref"),
        "turn": Use(mdp.CostReward, term="costs.turn", terminal=10.0),
        "speed": Use(mdp.CostReward, term="costs.speed"),
        "tips": Use(mdp.CostReward, term="costs.tips"),
        "grasp": Use(mdp.CostReward, term="costs.grasp"),
        "links": Use(mdp.CostReward, term="costs.links"),
        "support": Use(mdp.CostReward, term=SUPPORT),
        "tip_touch": Use(mdp.CostReward, term="costs.tip_touch"),
        "thumb_apart": Use(mdp.CostReward, term="costs.thumb_apart"),
        "fingers_apart": Use(mdp.CostReward, term="costs.fingers_apart"),
    },
    rewards={  # turn the cap on the reference, the twisting tips at the rim's height, the fingers slow and apart
        "turn": Reward(mdp.CostReward.cost, weight=-1.0),
        "speed": Reward(mdp.CostReward.cost, weight=-1.0),
        "tips": Reward(mdp.CostReward.cost, weight=-1.0),
        "grasp": Reward(mdp.CostReward.cost, weight=-1.0),
        "links": Reward(mdp.CostReward.cost, weight=-1.0),
        "support": Reward(mdp.CostReward.cost, weight=-1.0),
        "tip_touch": Reward(mdp.CostReward.cost, weight=-1.0),
        "thumb_apart": Reward(mdp.CostReward.cost, weight=-1.0),
        "fingers_apart": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
