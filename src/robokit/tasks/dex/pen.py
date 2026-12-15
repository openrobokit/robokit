# pyright: reportArgumentType=false
"""Pen: a palm-up hand (`end_effectors.NAMES`; Sharpa by default) spins a 14 cm pen about the palm normal; `PEN`."""

import functools
from dataclasses import dataclass
from typing import Dict, List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.costs import ControlCost, SensorCost, SupportCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import Sim, SimDriver, build_sim, mjcf_scene


@dataclass(frozen=True)
class Spin:
    """The episode the references cover, the heading's lead, the Sharpa's grasp, the contact skin, the fingers."""

    steps: int = 3000  # 15 s at the 5 ms step
    horizon: int = 100  # the 0.5 s plan
    pace: float = 2.7  # the heading's rate, rad/s
    lead: float = 2.0  # the most the heading leads the pen, rad
    turns: float = 3.2  # turns before the heading holds
    grasp: Tuple[float, ...] = (1.5843, 0.3491, 0.0697, -0.1677, 0.0732, 0.4392, 0.05, 0.6964, 0.5714, 0.4968, 0.0136,
                                0.5307, 0.4322, 0.5143, -0.0161, 0.4301, 0.351, 0.0586, 0.3965, -0.013, 0.6135, 0.5184)  # fmt: skip
    skin: float = (
        0.0025  # contact starts 2.5 mm out: the pen rests that far off the fingers, which meet it a step early
    )
    fingers: Tuple[str, ...] = (
        "index",
        "middle",
        "ring",
        "pinky",
        "thumb",
    )  # with the thumb (the last) off, two hold it


SPIN = Spin()


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "wuji": ((3.4533134163714646e-06, -0.000610944706500951, 0.5045399562606064), (0.5158732921799283, 0.487938624257406, -0.4936060237016677, -0.5021391627215122), (1.291, -0.27797940144444333, 0.14726640785490858, 0.0343078150909367, 0.5855106825900747, -0.003234113358779156, 0.7501746240385108, 0.48157864713120624, 0.7349568418756776, -0.04056853023293294, 0.47880071006121894, 0.2810363579672246, 0.7348192569113826, -0.10540107064194959, 0.34144187973407664, 0.1891675210431445, 0.7252083889819113, -0.1362869634724651, 0.3268359891571875, 0.18707072866720065)),
    "xhand": ((0.0011490051656116796, -0.006488323265315556, 0.5158404871068726), (0.5556312635620457, 0.44602756036408775, -0.43870948171164587, -0.5476014107034455), (1.3683597066559354, 1.1557529139252702, 0.12775610077068428, -0.09090610452956938, 0.9871779282606136, 0.7938165314373347, 1.0503589856159263, 0.371058152694415, 1.0729975817106694, 0.23310863678966598, 0.9281489409390781, 0.7527849125370398)),
    "leap": ((0.004056476436774626, -0.0022560145440087944, 0.49328920336227594), (0.016007422765163294, 0.7803253261346722, 0.09282537426971067, 0.6182391104588281), (0.29999896549333066, -0.8936474046219637, 0.8675708841018572, 1.1602166512588747, 0.5289764712742949, -0.7464473296013904, 0.3411721621843874, 1.087531821474861, 0.7186277279155867, -0.7649903649633745, 0.18802846185070943, 0.6377288005900256, 1.3164263993900873, 0.255616266528509, 1.0677470085881544, 0.11921251859672886)),
}  # fmt: skip
"""The Sharpa's grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _grasp(hand: str = "sharpa") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hand's root position, orientation and joints under the pen: the Sharpa's, else `MOVED`'s."""
    pos, quat, q = np.array([0, 0, 0.5]), np.array([0, np.sqrt(0.5), 0, np.sqrt(0.5)]), np.array(SPIN.grasp)
    if hand != "sharpa":
        pos, quat, q = (np.array(x) for x in MOVED[hand])
    return pos, quat, q


def build_spec(hand: str = "sharpa", plan: bool = False) -> mujoco.MjSpec:
    """The hand palm-up 0.5 m high, stiff, a 14 cm, 9 mm thick, 10 g pen on its tips; `plan`: capsules only, capped."""
    scene, (pos, quat, _) = end_effectors.dex_spec(end_effectors.hand_module(hand)), _grasp(hand)
    scene.option.timestep = 0.005
    root = scene.body(end_effectors.hand_module(hand).DEX_ROOT_RIGHT)
    root.pos, root.quat = pos, quat
    for geom in scene.geoms:  # the pen's contacts keep the pen's values
        if geom.contype or geom.conaffinity:
            geom.friction = [1.0, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.01, 1.0], [0.99, 0.999, 0.001]
    pen = scene.worldbody.add_body(name="pen", pos=[0.1438, 0.0047, 0.5836], quat=[0.7438, 0.0, 0.0, 0.6684])
    pen.add_freejoint()
    pen.add_geom(
        name="pen", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.0045, 0.0655, 0],
        quat=[np.sqrt(0.5), 0, np.sqrt(0.5), 0], solref=[0.01, 1.0], solimp=[0.99, 0.999, 0.001, 0.5, 2],
        margin=SPIN.skin, mass=0.01, friction=[1.0, 0.005, 1e-4], condim=4, rgba=[0.15, 0.45, 0.9, 1],
    )  # fmt: skip
    body = mujoco.mjtObj.mjOBJ_XBODY  # the body frame: the pen's inertial axes are arbitrary about its length
    scene.add_sensor(name="pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=body, objname="pen")
    scene.add_sensor(name="axis", type=mujoco.mjtSensor.mjSENS_FRAMEXAXIS, objtype=body, objname="pen")
    if plan:
        scene.option.iterations, scene.option.ls_iterations = 8, 8
        for geom in scene.geoms:
            if geom.type != mujoco.mjtGeom.mjGEOM_CAPSULE:
                geom.contype = geom.conaffinity = 0
    return scene


@functools.lru_cache(maxsize=None)
def _starts(seeds: int, seed0: int, noise: float, hand: str = "sharpa") -> List[Dict[str, np.ndarray]]:
    """Each seed's start: `noise` x (0.03 rad on joints, 2 mm and 8 deg on the pen), a 1 s settle, kept if it holds."""
    model, q0 = build_spec(hand).compile(), _grasp(hand)[2]
    n, states = len(q0), []  # the hand's joints come first, its actuators in their order
    for b in range(seeds):
        rng = np.random.default_rng(seed0 + b)
        while len(states) == b:
            q = q0 + noise * rng.uniform(-0.03, 0.03, n)
            yaw = noise * rng.uniform(-np.radians(8), np.radians(8))
            qpos = np.r_[q, model.qpos0[n:]]
            qpos[n : n + 2] += noise * rng.uniform(-0.002, 0.002, 2)
            w, z = qpos[n + 3], qpos[n + 6]  # the pen's quaternion turns about z only
            qpos[n + 3], qpos[n + 6] = (
                np.cos(yaw / 2) * w - np.sin(yaw / 2) * z,
                np.cos(yaw / 2) * z + np.sin(yaw / 2) * w,
            )
            probe = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": qpos, "ctrl": q})
            for _ in range(200):
                probe.step()
            state = probe.state()
            flat = abs(probe.data.xmat.numpy()[0, model.body("pen").id, 2, 0]) < np.sin(np.radians(10))
            held = state["qpos"][n + 2] > model.qpos0[n + 2] - 0.015 and np.linalg.norm(state["qvel"][n : n + 3]) < 0.02
            if (held and flat) or not noise:
                states.append(state)
    return states


def _setup(sim: Sim):
    """Each seed's `nworld // seeds` worlds from its start (`pen/starts`)."""
    seeds, seed0, noise, index = sim.mjm.numeric("pen/starts").data
    states = _starts(int(seeds), int(seed0), float(noise), end_effectors.NAMES[int(index)])
    for f in ("time", "qpos", "qvel", "act", "qacc_warmstart"):
        getattr(sim.data, f).assign(np.repeat(np.stack([s[f] for s in states]), sim.nworld // len(states), 0))


def build_scene(seeds: int = 1, seed0: int = 0, noise: float = 0.0, plan: bool = False, hand: str = "sharpa") -> Scene:
    """`seeds` starts, `num_envs // seeds` worlds each; MJCF numeric `pen/starts`: seeds, seed0, noise, hand."""
    states = _starts(seeds, seed0, noise, hand)
    spec = build_spec(hand, plan)
    spec.add_numeric(name="pen/starts", data=[seeds, seed0, noise, end_effectors.NAMES.index(hand)])
    return Scene(spec.compile(), setup=_setup, data=states[0], nconmax=48, njmax=300)


class Costs(Component):
    """The references, which `lead` moves on, and the costs on them, for the scene's starts (`pen/starts`)."""

    def __init__(self, env: Env):
        model = env.sim.mjm
        seeds, seed0, noise, index = model.numeric("pen/starts").data
        hand = end_effectors.NAMES[int(index)]
        states = _starts(int(seeds), int(seed0), float(noise), hand)
        q, h = _grasp(hand)[2], end_effectors.hand_module(hand)
        n, pos = len(q), model.sensor("pos").adr[0]
        self._env, self._pen, self._axis = env, n, model.sensor("axis").adr[0]
        self._ref = np.zeros((len(states), SPIN.steps + SPIN.horizon + 1, model.nsensordata), np.float32)
        self._ref[:, :, pos : pos + 3] = np.array([s["qpos"][n : n + 3] for s in states])[:, None]  # where it settled
        self.sensor_ref = wp.array(self._ref, dtype=float)
        """The pen's held centre and its heading `(seeds, T, nsensordata)`, which `lead` moves on."""
        self._heading = self._first = np.array([self._yaw(s["qpos"][n + 3 : n + 7]) for s in states])
        self.ctrl_ref = np.array(q)[None]
        """The action's reference `(1, nu)`: the grasp, the thumb clear."""
        self.ctrl_ref[:, model.jnt_qposadr[model.joint(h.DEX_FLEX_RIGHT["thumb"]).id]] -= (
            0.15  # the fingers carry the pen
        )
        fingers = [f"_{f}_" for f in SPIN.fingers if f in end_effectors.fingers(h)]
        self.heading = SensorCost(self.sensor_ref, {"axis": 60.0}, residual="heading")
        self.flat = SensorCost(self.sensor_ref, {"axis": [0.0, 0.0, 400.0]})
        self.centre = SensorCost(self.sensor_ref, {"pos": [20000.0, 20000.0, 100000.0]})
        self.grasp = ControlCost(0.22, self.ctrl_ref)  # the pull back to the grasp keeps the pen out of ring and pinky
        self.support = SupportCost("pen", fingers, 2, 10.0, SPIN.skin, free=True)
        self.lead(0)

    @staticmethod
    def _yaw(quat: np.ndarray) -> np.ndarray:
        """The heading of the pen's axis about z from its quaternions `(..., 4)`."""
        w, x, y, z = np.moveaxis(quat, -1, 0)
        return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y**2 + z**2))

    def lead(self, clock: int):
        """The heading from step `clock` on: at `SPIN.pace`, at most `SPIN.lead` ahead of the pen, for `SPIN.turns`."""
        if clock:  # each seed's first world is the one that executes
            worlds = self._env.sim.nworld // len(self._ref)
            yaw = self._yaw(self._env.sim.data.qpos.numpy()[::worlds, self._pen + 3 : self._pen + 7])
            self._heading = self._heading + (yaw - self._heading + np.pi) % (2 * np.pi) - np.pi
        angles = self._first[:, None] + SPIN.pace * self._env.dt * (clock + np.arange(SPIN.horizon + 1))
        final = self._first + 2 * np.pi * SPIN.turns
        angles = np.minimum(np.minimum(angles, self._heading[:, None] + SPIN.lead), final[:, None])
        rows = slice(clock, clock + SPIN.horizon + 1)
        self._ref[:, rows, self._axis], self._ref[:, rows, self._axis + 1] = np.cos(angles), np.sin(angles)
        self.sensor_ref.assign(self._ref)


PEN = EnvConfig(
    num_envs=1,
    dt=0.005,
    scene=build_scene,  # more seeds, Astra's reset noise, the planning model, other hands: `Build(build_scene, ...)`
    devices={"hand": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="hand"),  # offsets from the grasp
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "costs": Costs,
        "action": Use(mdp.ReferenceTarget, ref="costs.ctrl_ref"),
        "heading": Use(mdp.CostReward, term="costs.heading", terminal=10.0),
        "flat": Use(mdp.CostReward, term="costs.flat"),
        "centre": Use(mdp.CostReward, term="costs.centre"),
        "grasp": Use(mdp.CostReward, term="costs.grasp"),
        "support": Use(mdp.CostReward, term="costs.support"),
    },
    rewards={  # turn the pen's axis to the heading, keep it flat and its centre held
        "heading": Reward(mdp.CostReward.cost, weight=-1.0),
        "flat": Reward(mdp.CostReward.cost, weight=-1.0),
        "centre": Reward(mdp.CostReward.cost, weight=-1.0),
        "grasp": Reward(mdp.CostReward.cost, weight=-1.0),
        "support": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
