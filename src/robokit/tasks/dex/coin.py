# pyright: reportArgumentType=false
"""Coin: a palm-down hand (`end_effectors.NAMES`) walks a coin over its finger backs, flipping it at each; `COIN`."""

import functools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.costs import ControlCost, SensorCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import Sim, SimDriver, build_sim, mjcf_scene


@dataclass(frozen=True)
class Walk:
    """The episode the references cover, the Sharpa hand's pose and grasp, a flip's shape, the coin's size and skin."""

    steps: int = 2400  # 12 s at the 5 ms step
    horizon: int = 176  # a whole flip's 0.88 s plan
    root: Tuple[List[float], List[float]] = ([0, 0, 0.5], [np.sqrt(0.5), 0, np.sqrt(0.5), 0])  # fingers along +x
    grasp: np.ndarray = field(default_factory=lambda: np.array([
        0.6, 0.0, 0.3, 0.0, 0.3, 0.35, -0.1, 0.3, 0.2, 0.35, -0.04, 0.3, 0.2, 0.35, 0.04, 0.3, 0.2, 0.0, 0.35, 0.1, 0.3,
        0.2]))  # fingers slightly curled and spread, 1.5-3 mm apart  # fmt: skip
    keys: np.ndarray = field(default_factory=lambda: np.array([  # a flip against its phase s, from earlier plans' flips
        [0.0, 0.15, 0.35, 0.55, 0.8, 1.0],  # s
        [0.0, 0.1, 0.25, 0.55, 0.9, 1.0],  # lateral progress to the next finger
        [0.0, 0.0, 0.002, 0.003, 0.002, 0.0],  # lift, m
        [0.0, 0.43, 0.85, 1.45, 2.3, np.pi],  # roll, rad
    ]))  # fmt: skip
    half: float = 0.0011  # the coin's half thickness
    skin: float = 0.001  # contact starts 1 mm out, so it rests that far off


WALK = Walk()


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "wuji": ((0.0015072531335554552, -0.0009963769597007915, 0.49216975124013096), (-0.48775627677506217, 0.4957800688801715, 0.5224333162754378, -0.4933146742325327), (0.6761526134521381, -0.1873922239325596, 0.0316287566509693, 0.010108399865298205, 0.37072580324054594, 0.020366831001829486, 0.4295547833576556, 0.30917765154423194, 0.42439621505503855, 0.0008248462964010501, 0.4198699797190528, 0.2921303434543425, 0.3663523024881169, 0.007920923785248455, 0.4310998298588089, 0.31109724896832347, 0.5830091018840338, 0.035979854183755, 0.01611663085171973, 0.0038877047254547575)),
    "xhand": ((-0.002848515678319454, 0.003969216842013233, 0.48870613151974), (-0.42522400493357926, 0.5581342394468707, 0.49994642284846946, -0.5076655303113754), (0.2853453746473077, 1.128043207743981, 0.14178218101775117, 0.1208091750367251, 0.46146508125904084, 0.4767457171431693, 0.6399393258340731, 0.08181158115952795, 0.6950668048141487, 0.10794219561568286, 0.7430617516879406, 0.1501512204769439)),
    "leap": ((-0.007014168757072762, 0.012777749198930367, 0.5159581806774207), (0.7413155182952467, 0.04367734547324616, 0.6626486036104349, -0.09716182357387787), (-0.09360918534658666, -0.6442201042983009, 0.7830392632433194, 0.7701204826456056, 0.3022335648025552, -0.5808858927984321, -0.004586811482988715, 0.962342001578353, 0.43156489496672346, -0.6908955087311256, 0.22672712733639405, 0.2397621421413988, 0.6197524730217173, 0.25240069690140265, 0.9100142734310128, 0.17504766825499163)),
}  # fmt: skip
"""The Sharpa's grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _grip(hand: str = "sharpa") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hand's root position, orientation and joints: the Sharpa's own, else `MOVED`'s."""
    pos, quat = (np.array(x, float) for x in WALK.root)
    if hand == "sharpa":
        return pos, quat, WALK.grasp
    pos, quat, q = (np.array(x) for x in MOVED[hand])
    return pos, quat, q


def build_spec(plan: bool = False, hand: str = "sharpa") -> mujoco.MjSpec:
    """The hand palm down 0.5 m high and a 2-euro coin; `plan`: only capsules (if any) and the coin collide, capped."""
    scene, (pos, quat, _) = end_effectors.dex_spec(end_effectors.hand_module(hand)), _grip(hand)
    scene.option.timestep = 0.005
    root = scene.body(
        end_effectors.hand_module(hand).DEX_ROOT_RIGHT
    )  # fingers along +x, the index at +y; friction 1, stiff against itself
    root.pos, root.quat = pos, quat
    for geom in scene.geoms:
        if geom.contype or geom.conaffinity:
            geom.friction = [1.0, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.01, 1.0], [0.99, 0.999, 0.001]
    joints = list(scene.joints)  # the hand's
    coin = scene.worldbody.add_body(name="coin")  # a 2-euro coin: 25.75 mm across, 2.2 mm thick, 8.5 g
    coin.add_freejoint()
    coin.add_geom(
        name="coin", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012875, WALK.half, 0], solref=[0.01, 1.0],
        solimp=[0.99, 0.999, 0.001, 0.5, 2], margin=WALK.skin, mass=0.0085, friction=[1.0, 0.005, 1e-4], condim=4,
        rgba=[0.85, 0.68, 0.2, 1],
    )  # fmt: skip
    body = mujoco.mjtObj.mjOBJ_XBODY
    scene.add_sensor(name="pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=body, objname="coin")
    scene.add_sensor(name="normal", type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS, objtype=body, objname="coin")
    for j in joints:  # the hand joints' speeds, for a smoothing cost
        scene.add_sensor(
            name=j.name, type=mujoco.mjtSensor.mjSENS_JOINTVEL, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=j.name
        )
    if plan:
        scene.option.iterations, scene.option.ls_iterations = 8, 8
        capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
        capsules = any(g.type == capsule and (g.contype or g.conaffinity) for g in scene.geoms)
        for geom in scene.geoms:
            if capsules and geom.type != capsule and geom.name != "coin":
                geom.contype = geom.conaffinity = 0
    return scene


def _phalanges(hand: str, sim: Sim, world: int = 0) -> Tuple[np.ndarray, ...]:
    """Each finger's (thumb's aside) proximal phalanx as a capsule in `sim`'s world: centre, axis, its top's height."""
    h, model, xpos = end_effectors.hand_module(hand), sim.mjm, sim.data.xpos.numpy()[world]
    if hand == "sharpa":  # its fitted capsules
        pp = [model.geom(f"right_{f}_PP_fit").id for f in end_effectors.fingers(h)[1:]]
        xmat = sim.data.geom_xmat.numpy()[world, pp]
        return sim.data.geom_xpos.numpy()[world, pp], xmat[:, :, 2], model.geom_size[pp, 0]
    centre, axis, top = [], [], []
    for f in end_effectors.fingers(h)[1:]:  # from the knuckle's last joint to the next joint; the top by a ray down
        knuckle = max(
            model.jnt_bodyid[
                [model.joint(j).id for j in (h.DEX_FLEX_RIGHT[f], h.DEX_ABD_RIGHT.get(f, h.DEX_FLEX_RIGHT[f]))]
            ]
        )
        nxt = next(b for b in range(model.nbody) if model.body_parentid[b] == knuckle and model.body_jntnum[b])
        a, n = xpos[knuckle], sim.data.xaxis.numpy()[world, model.body_jntadr[nxt]]  # the next joint: anywhere on n
        b = xpos[nxt] - (xpos[nxt] - a) @ n * n
        mine = [g for g in range(model.ngeom) if model.geom_bodyid[g] == knuckle and model.geom_contype[g]]
        groups = np.isin(np.arange(6), model.geom_group[mine]).astype(np.uint8)
        up, _ = sim.ray((a + b) / 2 + [0, 0, 0.05], [0, 0, -1.0], groups, True, -1, world)
        centre.append((a + b) / 2)
        axis.append((b - a) / np.linalg.norm(b - a))
        top.append(0.05 - up if up >= 0 else 0.01)
    return np.array(centre), np.array(axis), np.array(top)


@functools.lru_cache(maxsize=None)
def _starts(
    seeds: int, seed0: int, hand: str = "sharpa"
) -> Tuple[mujoco.MjModel, List[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Each seed's start settled on C MuJoCo, kept if flat with fingers apart, and each finger's lane on it."""
    h, model, (_, _, grasp) = end_effectors.hand_module(hand), build_spec(hand=hand).compile(), _grip(hand)
    n, nv, finger = (
        len(grasp),
        model.nv,
        end_effectors.finger_of(h, model),
    )  # hand joints, all dofs (the coin's last), owners
    names = [model.body(b).name for b in range(model.nbody)]
    owner = np.array([next((i for i, f in enumerate(end_effectors.FINGERS) if f"_{f}_" in names[b]), finger[b] if finger[b] >= 0
                           else 5) for b in model.geom_bodyid])  # its finger, else 5: the palm  # fmt: skip
    act = model.actuator_trnid[:, 0]  # each actuator's joint
    # 0.03 rad joints, 2 mm and 8 deg coin tilt on the index's proximal phalanx, a 1 s settle
    at_grasp = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": np.r_[grasp, model.qpos0[n:]]})
    centre, _, top = _phalanges(hand, at_grasp)
    start = centre[0] + [0, -0.003, top[0] + WALK.half + WALK.skin + 0.002]
    others = [end_effectors.FINGERS.index(f) for f in end_effectors.fingers(h)[1:]]
    rngs = [np.random.default_rng(seed0 + b) for b in range(seeds)]
    states: List[Dict[str, np.ndarray]] = [{}] * seeds
    geometry: List[Tuple[np.ndarray, ...]] = [()] * seeds
    tries = 0
    probe = build_sim(model, "mujoco", seeds, nconmax=64, njmax=400)  # each seed's next try a world
    while not all(states):  # each seed tries until kept, on its own draws
        pending, tries = [b for b in range(seeds) if not states[b]], tries + 1
        probe.reset(wp.ones(seeds, dtype=int))
        qpos, ctrl = probe.data.qpos.numpy(), probe.data.ctrl.numpy()
        for b in pending:
            q = grasp + rngs[b].uniform(-0.03, 0.03, n)
            tilt = rngs[b].uniform(-np.radians(8), np.radians(8))
            qpos[b, :n], ctrl[b] = q, q[act]
            qpos[b, n : n + 3] = start + np.array([*rngs[b].uniform(-0.002, 0.002, 2), 0])
            qpos[b, n + 3 : n + 7] = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]
        probe.data.qpos.assign(qpos)
        probe.data.ctrl.assign(ctrl)
        for _ in range(200):
            probe.step()
        for b in pending:  # its settled state's contacts and pose, on the CPU
            state = probe.state(b)
            sim = build_sim(model, "mujoco", 1, cpu_state=True, data=state)
            g = owner[sim.contacts()["geom"]]
            kiss = np.any((g[:, 0] != g[:, 1]) & np.isin(g, others).all(1))  # two fingers touch
            flat = sim.data.xmat.numpy()[0, model.body("coin").id, 2, 2] > np.cos(np.radians(30))
            if (flat and not kiss and np.linalg.norm(state["qvel"][nv - 6 : nv - 3]) < 0.02) or tries == 200:
                states[b], geometry[b] = state, _phalanges(hand, sim)
    # each finger's centreline and the coin's resting height on it, at the coin's x
    centre, axis = np.array([g[0] for g in geometry]), np.array([g[1] for g in geometry])
    x0, lines = np.array([s["qpos"][n] for s in states]), centre[..., 1]
    tops = centre[..., 2] + (x0[:, None] - centre[..., 0]) * axis[..., 2] / axis[..., 0] + geometry[0][2]
    tops, slope = tops + WALK.half + WALK.skin, np.arctan2(-axis[..., 2], axis[..., 0]).mean(1)
    lanes = lines + np.r_[-0.004, np.zeros(len(others) - 2), 0.004]  # 4 mm inside the outer fingers, else it falls
    # the fingers' knuckle (flexion, side swing) commands, -1 for none; goal k rests the coin on order[k % len]
    index = {j: a for a, j in enumerate(act)}
    knuckles = np.array([[index[model.joint(h.DEX_FLEX_RIGHT[f]).id], index.get(model.joint(h.DEX_ABD_RIGHT[f]).id, -1) if f in h.DEX_ABD_RIGHT
                          else -1] for f in end_effectors.fingers(h)[1:]])  # fmt: skip
    cup = [a for a, j in enumerate(act) if finger[model.jnt_bodyid[j]] < 0]  # joints on the palm, e.g. a metacarpal
    order = (*range(len(others)), *range(len(others) - 2, 0, -1))  # index to the last finger and back
    return model, states, {
        "owner": owner, "x0": x0, "lines": lines, "tops": tops, "slope": slope, "lanes": lanes, "order": order,
        "knuckles": knuckles, "cup": cup, "grasp": grasp[act], "coin": n,
    }  # fmt: skip


def _setup(sim: Sim):
    """Each seed's `nworld // seeds` worlds from its start (`coin/starts`)."""
    seeds, seed0, index = (int(x) for x in sim.mjm.numeric("coin/starts").data)
    states = _starts(seeds, seed0, end_effectors.NAMES[index])[1]
    for f in ("time", "qpos", "qvel", "act", "qacc_warmstart"):
        getattr(sim.data, f).assign(np.repeat(np.stack([s[f] for s in states]), sim.nworld // seeds, 0))


def build_scene(seeds: int = 1, seed0: int = 0, plan: bool = False, hand: str = "sharpa") -> Scene:
    """`seeds` starts, `num_envs // seeds` worlds each; MJCF numeric `coin/starts`: seeds, seed0, hand."""
    _, states, _ = _starts(seeds, seed0, hand)
    spec = build_spec(plan=plan, hand=hand)
    spec.add_numeric(name="coin/starts", data=[seeds, seed0, end_effectors.NAMES.index(hand)])
    return Scene(spec.compile(), setup=_setup, data=states[0], nconmax=64, njmax=400)


class Costs(Component):
    """The starts' geometry, the references the caller leads and the costs on them, for the scene's `coin/starts`."""

    def __init__(self, env: Env):
        seeds, seed0, index = (int(x) for x in env.sim.mjm.numeric("coin/starts").data)
        model, _, self.geometry = _starts(seeds, seed0, end_effectors.NAMES[index])
        """The starts' geometry: each geom's finger (`owner`), the coin's `lines`, `tops`, `lanes`, goals' `order`..."""
        grasp, swing = self.geometry["grasp"], [a for a in self.geometry["knuckles"][:, 1] if a >= 0]
        rows = WALK.steps + WALK.horizon + 1
        self.sensor_ref = wp.zeros((seeds, rows, model.nsensordata), dtype=float)
        """The coin's centre and face normal `(seeds, T, nsensordata)`, which the caller leads."""
        self.ctrl_ref = wp.array(np.tile(grasp.astype(np.float32), (seeds, rows, 1)), dtype=float)
        """The action's reference `(seeds, T, nu)`: the feed-forward, which the caller leads."""
        weight = np.full(model.nu, 0.2)
        weight[swing] = 20.0
        speeds = {model.joint(j).name: 0.1 for j in range(self.geometry["coin"])}  # a small cost on joint speed: smooth
        # the side swings and any metacarpal cupping within 0.06 rad of the grasp: fingers rarely touch
        self.bounds, side = model.actuator_ctrlrange.copy(), [*swing, *self.geometry["cup"]]
        """The commands' bounds `(nu, 2)`: the side swings and any cupping near the grasp."""
        self.bounds[side] = grasp[side, None] + [-0.06, 0.06]
        self.coin = SensorCost(self.sensor_ref, {"pos": 20000.0, "normal": 20.0} | speeds)
        self.grasp = ControlCost(weight, self.ctrl_ref)


class Commands(mdp.ReferenceTarget):
    """`mdp.ReferenceTarget` about the feed-forward `ctrl_ref`, within the `bounds` of `costs`."""

    def __init__(self, env: Env, costs: Costs):
        super().__init__(env, ref=costs.ctrl_ref, bounds=costs.bounds)


COIN = EnvConfig(
    num_envs=1,
    dt=0.005,
    scene=build_scene,  # more seeds, the planning model, other hands: `Build(build_scene, seeds=..., hand=...)`
    devices={"hand": SimDriver},
    actions=Action(Commands.targets, device="hand"),  # offsets from the feed-forward
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "costs": Costs,
        "action": Commands,
        "coin": Use(mdp.CostReward, term="costs.coin"),
        "grasp": Use(mdp.CostReward, term="costs.grasp"),
    },
    rewards={  # track the coin through each flip, keep the side swings at the feed-forward and the hand smooth
        "coin": Reward(mdp.CostReward.cost, weight=-1.0),
        "grasp": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
