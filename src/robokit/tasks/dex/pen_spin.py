"""HandSpin's pen spin: a right hand (Sharpa Wave's by default) twirls a pen about its palm normal, on any backend."""

import functools
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import PhysXConfig, SimDriver
from robokit.xform.warp.torch_wrappers import axis_angle_to_quaternion, quaternion_multiply, quaternion_to_matrix


@dataclass(frozen=True)
class Hand:
    """A right hand as the pen spin models it, by default the Sharpa Wave's; `Rig.hand`: the scene's, any."""

    name: str = "sharpa"
    fingers: Tuple[str, ...] = ("index", "middle", "ring", "pinky")
    joint_names: Tuple[str, ...] = (
        "right_thumb_CMC_FE", "right_thumb_CMC_AA", "right_thumb_MCP_FE", "right_thumb_MCP_AA", "right_thumb_IP",
        "right_index_MCP_FE", "right_index_MCP_AA", "right_index_PIP", "right_index_DIP", "right_middle_MCP_FE",
        "right_middle_MCP_AA", "right_middle_PIP", "right_middle_DIP", "right_ring_MCP_FE", "right_ring_MCP_AA",
        "right_ring_PIP", "right_ring_DIP", "right_pinky_CMC", "right_pinky_MCP_FE", "right_pinky_MCP_AA",
        "right_pinky_PIP", "right_pinky_DIP",
    )  # fmt: skip
    contact_links: Tuple[str, ...] = (
        "right_index_MCP_VL", "right_index_PP", "right_index_MP", "right_index_DP", "right_index_elastomer",
        "right_middle_MCP_VL", "right_middle_PP", "right_middle_MP", "right_middle_DP", "right_middle_elastomer",
        "right_ring_MCP_VL", "right_ring_PP", "right_ring_MP", "right_ring_DP", "right_ring_elastomer",
        "right_pinky_MCP_VL", "right_pinky_PP", "right_pinky_MP", "right_pinky_DP", "right_pinky_elastomer",
        "right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_thumb_elastomer", "right_hand_C_MC",
        "right_pinky_MC",
    )  # fmt: skip
    """The links the pen's contacts are read from."""
    link_group: Tuple[int, ...] = (0,) * 5 + (1,) * 5 + (2,) * 5 + (3,) * 5 + (4,) * 4 + (5,) * 2
    """Each contact link's load group: the four fingers, the thumb, the palm."""
    nominal_q: Tuple[float, ...] = (0.8, 0.0, 0.5, 0.0, 0.4, 0.35, 0.0, 1.0, 0.4, 0.35, 0.0, 1.0, 0.4, 0.35, 0.0, 1.0, 0.4, 0.1, 0.35, 0.0, 1.0, 0.4)  # fmt: skip
    """The cradle posture: proximal phalanges raised, middle and distal ones curled, the thumb above the pen."""
    root: Tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    """Its root's pose in the mount's frame (Sharpa's palm, every hand's palm-frame bounds and library), 7D."""
    mount_height: float = 0.25
    mount_pitch: Tuple[Tuple[str, float], ...] = (("palm_up", 0.17), ("palm_flat", 0.0))
    """Each mount's finger pitch below level (rad); palm up, R_x(pi) R_y(pi/2 - pitch)."""

    def mount_wxyz(self, mount: str) -> Tuple[float, float, float, float]:
        """The hand's mount quaternion: palm normal up, the fingers along world +X dropping by the mount's pitch."""
        a = 0.5 * (math.pi / 2 - dict(self.mount_pitch)[mount])
        return (0.0, math.cos(a), 0.0, math.sin(a))  # R_x(pi) R_y(a)


HAND = Hand()
PENS = {  # end-to-end length, radius (a hexagon's apothem) in m, mass in kg
    "pen250": {"length": 0.250, "radius": 0.00745, "mass": 0.030},
    "pen180": {"length": 0.180, "radius": 0.00745, "mass": 0.0216},
    "pen180hex": {"length": 0.180, "radius": 0.00745, "mass": 0.0216, "hex": True},
}
RewardName = Literal["success", "failure", "progress", "action_magnitude", "action_rate", "joint_velocity",
                     "joint_acceleration", "pen_force", "pen_speed", "pen_roll"]  # fmt: skip
REWARDS: Tuple[Tuple[RewardName, float], ...] = (
    ("success", 200.0), ("failure", -40.0), ("progress", 60.0), ("action_magnitude", -0.02), ("action_rate", -0.02),
    ("joint_velocity", -0.02), ("joint_acceleration", -0.02), ("pen_force", -1.0), ("pen_speed", -10.0),
    ("pen_roll", -0.2),
)  # fmt: skip
"""Reward weights per second (a step's: times the 0.05 s step)."""


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "wuji": ((-0.0014759362292478756, 0.002184781888632826, -0.00403485638088881), (0.0013964767575804834, 0.7102411814065779, 0.7039360513283169, 0.0054359660734136445), (0.9020730336246933, -0.2468750082646989, 0.09483917317709334, 0.03067413649721834, 0.5935014612286753, -0.021657409899685735, 0.7343292141792231, 0.47027584645556253, 0.6851788599111469, -0.02650868348155018, 0.655303393272264, 0.40424425573499123, 0.6453878428923076, -0.045092959471759286, 0.6503257373999674, 0.407898999672911, 0.7256199026517858, -0.10050956535281849, 0.4598340552376451, 0.28013526055849436)),
    "xhand": ((0.0028047017889434103, 0.02050210890573544, -0.008158715292179299), (0.0036445628198353464, 0.6961396267442242, 0.7127204614821303, 0.08605742863323183), (0.8682599342651578, 1.0994826975814518, 0.14529724454987747, -0.07715227532761704, 0.9447023122336602, 0.6788511286972607, 0.9158213958595467, 0.610446633156343, 0.927235099046372, 0.6044801593176317, 0.9462161062104655, 0.6007429095310641)),
    "leap": ((-0.029366883069162786, 0.02204320057573573, -0.0028919358165797023), (0.9873093350569015, 0.12703017867461808, -0.05751222631576063, -0.07599970025992388), (0.3687137844836644, -0.6575743788324655, 0.7909246869093502, 0.9947651656192362, 0.8190853323554996, -0.5892479547896141, -0.24666328448063135, 1.3407018825758379, 0.8895111378018237, -0.7138620484907667, 0.656213952635243, -0.366, 0.8651141784124909, 0.2999251677419018, 0.8980860288955509, 0.1785369559690126)),
}  # fmt: skip
"""Sharpa's nominal grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _hand_model(name: str) -> Hand:
    """The hand `name` (`end_effectors.NAMES`): Sharpa's `HAND`, or another's MJCF (servos, collision bodies)."""
    if name == "sharpa":
        return HAND
    other = end_effectors.hand_module(name)
    model = end_effectors.dex_spec(other).compile()
    pos, quat, q = (np.array(x) for x in MOVED[name])
    for f in [
        f for f in end_effectors.fingers(other)[1:] if f in other.DEX_ABD_RIGHT
    ]:  # unspread, as Sharpa's cradle (a wider hand's cross)
        j = model.joint(other.DEX_ABD_RIGHT[f])
        q[model.jnt_qposadr[j.id]] = np.clip(0.0, *j.range)
    joints = model.actuator_trnid[:, 0]
    collide = (model.geom_contype > 0) | (model.geom_conaffinity > 0)
    links = [b for b in range(1, model.nbody) if collide[model.geom_bodyid == b].any()]
    group = {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
        0: 4,
        -1: 5,
    }  # `end_effectors.FINGERS`' to the load groups: four fingers, thumb, palm
    finger = end_effectors.finger_of(other, model)
    return Hand(name, tuple(f for f in end_effectors.fingers(other) if f != "thumb"), tuple(model.joint(j).name for j in joints),
                tuple(model.body(b).name for b in links), tuple(group[int(finger[b])] for b in links),
                tuple(q[model.jnt_qposadr[joints]].tolist()), tuple(np.r_[pos, quat].tolist()))  # fmt: skip


@dataclass(frozen=True)
class PenSpinConfig:
    """The task, its physics and its domain randomization."""

    num_envs: int = 4096
    library: str = ""
    """The reset library (`reset_library.pt`, quaternions xyzw)."""
    pen: str = "pen250"
    mount: str = "palm_up"
    chain_probability: float = 0.25
    start_mode: str = "train"
    """`train`: SGS, uniform and canonical slices; `uniform`; `canonical`; `canonical_cycle`: world i, row i."""
    sgs_history: int = 100
    randomization_strength: float = 0.0
    """Domain randomization's strength in [0, 1] (0 by default, the gravity curriculum being off)."""
    seed: int = 0
    device: str = "cuda"


def build_scene(*, task: PenSpinConfig, hand: str = "sharpa") -> Scene:
    """The mounted `hand` (`end_effectors.NAMES`) and `task`'s pen; the MJCF names both (`Rig`)."""
    spec = scene_spec(task.pen, task.mount, hand=hand)
    spec.add_text(name="pen_spin/task", data=json.dumps({"hand": hand, **asdict(task)}))
    return Scene(spec, torch_stream=True, nconmax=64, njmax=300, nccdmax=64, sort_pairs=True, device=task.device)


class Rig(Component):
    """The task and the hand the scene's MJCF names (`pen_spin/task`), and where the sim keeps the hand and the pen."""

    def __init__(self, env: Env):
        m, device = env.sim.mjm, env.device
        task = json.loads(env.sim.text("pen_spin/task"))
        self.sim, self.hand = env.sim, _hand_model(task.pop("hand"))
        self.task = PenSpinConfig(**task)
        joints, pen, adr = [m.joint(name).id for name in self.hand.joint_names], m.joint("pen").id, m.sensor_adr
        self.qpos = torch.tensor(m.jnt_qposadr[joints], device=device)
        """The hand's qpos addresses (`Hand.joint_names` order): on the GPU, as a host list index waits on it."""
        self.qvel = torch.tensor(m.jnt_dofadr[joints], device=device)
        """Their qvel addresses."""
        self.pen = int(m.jnt_bodyid[pen])
        """The pen's body."""
        self.pen_q, self.pen_v = int(m.jnt_qposadr[pen]), int(m.jnt_dofadr[pen])
        """The pen's free joint's first qpos and qvel addresses."""
        self.every = round(1 / (m.opt.timestep * 240))
        """Physics steps per 1/240 s, the contacts read at each one's last."""
        self.contacts = int(adr[m.sensor(f"pen_{self.hand.contact_links[0]}").id])
        """The first pen contact sensor's address (`Hand.contact_links` order, 3 values each)."""
        self.q, self.qd = (int(adr[m.sensor(f"{x}_{self.hand.joint_names[0]}").id]) for x in ("q", "qd"))
        """The first joint position and velocity sensors' addresses."""

    def pen_state(self) -> Tuple[torch.Tensor, ...]:
        """The joints and speeds (`Hand.joint_names` order), the pen's position, wxyz and velocity (its centre's)."""
        d, p, v = self.sim.data.torch, self.pen_q, self.pen_v
        wxyz = d.qpos[:, p + 3 : p + 7]
        rot = quaternion_to_matrix(wxyz)
        w = _rotate(rot, d.qvel[:, v + 3 : v + 6])  # MuJoCo's: the origin's velocity, the angular one in the body frame
        com = _rotate(rot, wp.to_torch(self.sim.model.body_ipos)[:, self.pen].expand_as(w))
        vel = torch.cat([d.qvel[:, v : v + 3] + torch.linalg.cross(w, com), w], -1)
        return d.qpos[:, self.qpos], d.qvel[:, self.qvel], d.qpos[:, p : p + 3], wxyz, vel

    def pen_contacts(self) -> torch.Tensor:
        """`(worlds, physics steps, links)`: each `Hand.contact_links` link's normal force on the pen, the last step."""
        every, a = self.every, self.contacts
        sensordata = self.sim.data.torch.substep_sensordata
        return sensordata[every - 1 :: every, :, a : a + 3 * len(self.hand.contact_links) : 3].transpose(0, 1)

    def place(self, mask: torch.Tensor, root_wxyz: torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
              pen_pos: torch.Tensor, pen_wxyz: torch.Tensor, pen_vel: torch.Tensor):  # fmt: skip
        """Move the masked worlds' mount (mocap), joints and pen (`pen_vel`: its centre's), with no warm start."""
        d, p, v, m1 = self.sim.data.torch, self.pen_q, self.pen_v, mask[:, None]
        rot = quaternion_to_matrix(pen_wxyz)
        com = _rotate(rot, wp.to_torch(self.sim.model.body_ipos)[:, self.pen].expand_as(pen_pos))
        linear = pen_vel[:, :3] - torch.linalg.cross(pen_vel[:, 3:], com)
        qpos, qvel = d.qpos.clone(), d.qvel.clone()
        qpos[:, self.qpos], qvel[:, self.qvel] = q, qd
        qpos[:, p : p + 7] = torch.cat([pen_pos, pen_wxyz], -1)
        qvel[:, v : v + 6] = torch.cat([linear, _rotate(rot.transpose(-1, -2), pen_vel[:, 3:])], -1)
        d.mocap_quat[:, 0] = torch.where(m1, root_wxyz, d.mocap_quat[:, 0])
        d.qpos[:] = torch.where(m1, qpos, d.qpos)
        d.qvel[:] = torch.where(m1, qvel, d.qvel)
        d.qacc_warmstart[:] = torch.where(m1, 0.0, d.qacc_warmstart)


def _hand_driver(sim: Any) -> SimDriver:
    """The hand's position servos in `Hand.joint_names` order, its joint sensors' (`q_*`)."""
    names = [sim.mjm.sensor(i).name for i in range(sim.mjm.nsensor)]
    return SimDriver(sim, [name[2:] for name in names if name.startswith("q_")])


def _rotate(rot: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (rot @ v[..., None])[..., 0]


def _unwrap(previous: torch.Tensor, wrapped: torch.Tensor, predicted: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Continue an unwrapped angle; a predicted change picks the branch."""
    delta = wrapped - torch.remainder(previous + math.pi, 2 * math.pi) + math.pi
    if predicted is not None:
        delta = delta - 2 * math.pi * torch.round((delta - predicted) / (2 * math.pi))
    else:
        delta = delta - 2 * math.pi * torch.round(delta / (2 * math.pi))
    return previous + delta


class Spin(Component):
    """The pen spin (SGS resets, chained 90 deg goals): the action, observations, rewards, terminations and reset."""

    def __init__(self, env: Env, rig: Rig):
        self.config = c = rig.task
        n, device = env.num_envs, env.device
        self.num_envs, self.device, self.dt = n, device, env.dt
        self.max_steps, self.goal_steps = math.ceil(8.0 / self.dt - 1e-6), round(4.0 / self.dt)  # 8 s, 4 s a goal
        library = torch.load(c.library, map_location="cpu", weights_only=False)
        if library.get("quaternion_order") != "xyzw" or library.get("object", "pen250") != c.pen:
            raise ValueError(f"{c.library}: not a {c.pen} library with xyzw quaternions")
        if library.get("mount", "palm_up") != c.mount:
            raise ValueError(f"{c.library} was generated on the {library.get('mount')} mount, not {c.mount}")
        self.rig, self.hand = rig, rig.hand
        if library.get("hand", "sharpa") != self.hand.name:
            raise ValueError(
                f"{c.library} was generated for the {library.get('hand', 'sharpa')} hand, not {self.hand.name}"
            )
        lib = {k: library[k].to(device) for k in ("q", "qd", "q_target", "pen_pos", "pen_vel", "theta", "canonical")}
        lib["pen_wxyz"] = library["pen_quat"].to(device)[:, [3, 0, 1, 2]]
        lib["pen_axis"] = quaternion_to_matrix(lib["pen_wxyz"])[..., 2]
        self.lib, self.rest = lib, library["rest_center"].to(device).float()
        self.canonical = torch.nonzero(lib["canonical"])[:, 0]
        spec = PENS[c.pen]
        self.pen_mass = spec["mass"]
        self.sim, self.driver, m = env.sim, env.devices["hand"], env.sim.mjm
        joints = [m.joint(name).id for name in self.hand.joint_names]
        acts = [list(m.actuator_trnid[:, 0]).index(j) for j in joints]  # each joint's position servo
        kw = {"dtype": torch.float32, "device": device}
        self.lower, self.upper = torch.tensor(m.jnt_range[joints], **kw).unbind(-1)
        self.kp0 = torch.tensor(m.actuator_gainprm[acts, 0], **kw).repeat(n, 1)
        self.kd0 = torch.tensor(-m.actuator_biasprm[acts, 2], **kw).repeat(n, 1)
        self.effort = torch.tensor(m.jnt_actfrcrange[joints, 1], **kw)
        self.kp, self.kd = self.kp0.clone(), self.kd0.clone()
        pen = rig.pen
        self.inertia0 = torch.tensor(m.body_inertia[pen], **kw)
        hand = [g for g in range(m.ngeom) if m.geom_bodyid[g] != pen]
        self.hand_geoms = torch.tensor(hand, device=device)
        self.coefficient = torch.tensor(m.geom_friction[hand, 0] / m.geom_friction[hand, 0].min(), **kw)
        if c.randomization_strength > 0:  # each world's rows of the randomized model fields, before the first graph
            fields = ("geom_friction", "body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm")
            self.model = {k: wp.to_torch(getattr(self.sim.model, k)) for k in fields}
        self.acts = torch.tensor(acts, device=device)
        self.mount_wxyz = torch.tensor(HAND.mount_wxyz(c.mount), device=device)
        self.group = torch.tensor(self.hand.link_group, device=device)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=device)  # made once: a host tensor copy waits on the GPU
        size = len(lib["q"])
        rows = torch.arange(n, device=device)
        bucket = rows % 100
        self.slice = torch.where(bucket < 5, 1, torch.where(bucket < 10, 2, 0))  # 90% sgs, 5% uniform, 5% canonical
        if c.start_mode != "train":
            self.slice[:] = 1 if c.start_mode == "uniform" else 2
        self.outcomes = torch.zeros(
            size + 1, c.sgs_history, device=device
        )  # SGS: each row's last outcomes; row `size`: none
        self.count = torch.zeros(size + 1, dtype=torch.long, device=device)
        self.cursor = torch.zeros(size + 1, dtype=torch.long, device=device)
        z, long, bool_ = self._zeros, torch.long, torch.bool
        self.length, self.row, self.goal_count, self.goal_start, self.hold, self.flight = (
            z(dtype=long) for _ in range(6)
        )
        self.pending, self.chain = z(dtype=bool_), z(dtype=bool_)
        self.phi, self.theta, self.theta_goal, self.observed_theta = z(), z(), z(), z()
        j = len(joints)
        self.target, self.action, self.previous_action, self.pending_action = z(j), z(j), z(j), z(j)
        self.previous_qd, self.qdd, self.tau = z(j), z(j), z(j)
        self.friction, self.mass, self.gain, self.bias, self.com = z(), z(), torch.ones(n, 2, device=device), z(3), z()
        self.delay, self.phase, self.latency = z(dtype=long), z(dtype=long), z(dtype=bool_)
        self.truth, self.latched, self.age = z(4, 6), z(6), z()
        self.history, self.geometry, self.group_force = z(3, 4 * j + 9), z(4), z(6)  # 3 frames
        self.pulse, self.pulse_torque, self.pulse_left, self.next_pulse = (
            z(3),
            z(3),
            z(),
            2 + 3 * torch.rand(n, device=device),
        )
        self.force, self.torque = z(3), z(3)
        self.root_pos, self.root_wxyz = torch.tensor([0.0, 0.0, HAND.mount_height], device=device).repeat(n, 1), z(4)
        self.position, self.direction, self.speed, self.roll, self.tilt, self.rel = z(3), z(3), z(), z(), z(), z(3)
        self.failure, self.done_success, self.goal_timeout = (z(dtype=bool_) for _ in range(3))
        self.peak = z()
        self.log: Dict[str, torch.Tensor] = {}
        self.q, self.qd, self.pen_vel, self.sums = z(j), z(j), z(6), z(len(REWARDS))
        self.rewards: Dict[str, torch.Tensor] = {}
        self.time_out = z(dtype=bool_)  # a timeout even where the episode also ended

    def _zeros(self, *shape: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Zeros of `shape` for each world."""
        return torch.zeros(self.num_envs, *shape, dtype=dtype, device=self.device)

    @property
    def strength(self) -> float:
        return self.config.randomization_strength

    def start(self, env: Env, mask: torch.Tensor):
        """Start the masked worlds from library rows (SGS, uniform or canonical by slice): `Reset(Spin.start)`."""
        c, n, dev, s, lib = self.config, self.num_envs, self.device, self.strength, self.lib
        m, m1 = mask, mask[:, None]
        self.record(mask & self.pending, torch.zeros(n, device=dev))  # first goals never reached
        size = len(lib["q"])
        p = self.outcomes[:size].sum(-1) / self.count[:size].clamp(min=1)
        p = torch.where(self.count[:size] == 0, 0.5, p)
        eps, t = 1e-4, 0.5  # the rows solved half the time weigh most
        w = ((p + eps).pow(t) * (1 - p + eps).pow(1 - t)).clamp(min=eps) + eps
        sgs = torch.multinomial((w.log() / 2.0).softmax(0), n, replacement=True)  # at temperature 2
        uniform = torch.randint(size, (n,), device=dev)
        canonical = self.canonical[torch.randint(len(self.canonical), (n,), device=dev)]
        if c.start_mode == "canonical_cycle":
            canonical = self.canonical[torch.arange(n, device=dev) % len(self.canonical)]
        row = torch.where(self.slice == 1, uniform, torch.where(self.slice == 2, canonical, sgs))
        self.row = torch.where(m, row, self.row)
        f0, lo, hi = 0.6, 0.4, 0.9  # the pen's friction: nominal (the scene's), low, high
        draw = 2 * torch.rand(n, device=dev) - 1
        friction = f0 + s * torch.where(draw < 0, (f0 - lo) * draw, (hi - f0) * draw)
        self.friction = torch.where(m, friction, self.friction)
        self.mass = torch.where(m, self.pen_mass * (1 + 0.3 * s * (2 * torch.rand(n, device=dev) - 1)), self.mass)
        self.gain = torch.where(m1, torch.exp((2 * torch.rand(n, 2, device=dev) - 1) * math.log(1.25) * s), self.gain)
        bias = (2 * torch.rand(n, 3, device=dev) - 1) * 0.004 * s  # the perceived pen position's bias (m)
        self.bias = torch.where(m1, bias, self.bias)
        delay = torch.randint(0, 3, (n,), device=dev) * int(s > 0)  # the perception's: 0-2 steps
        self.delay = torch.where(m, delay, self.delay)
        self.phase = torch.where(m, (torch.rand(n, device=dev) * 2).long(), self.phase)
        self.latency = torch.where(m, torch.rand(n, device=dev) < 0.5 * s, self.latency)
        com = (2 * torch.rand(n, device=dev) - 1) * 0.04 * s  # the pen's centre along its axis (m)
        self.com = torch.where(m, com, self.com)
        if s > 0:  # the pen's friction (the hand's geoms carry it), mass, inertia and centre and the servos' gains
            model, pen, f = self.model, self.rig.pen, self.coefficient * self.friction[:, None]
            model["geom_friction"][:, self.hand_geoms] = torch.stack([f, 0.002 * f, torch.full_like(f, 1e-4)], -1)
            model["body_mass"][:, pen] = self.mass
            model["body_inertia"][:, pen] = self.inertia0 * (self.mass / self.pen_mass)[:, None]
            model["body_ipos"][:, pen] = torch.stack(
                [torch.zeros_like(self.com), torch.zeros_like(self.com), self.com], -1
            )
            self.kp, self.kd = self.kp0 * self.gain[:, :1], self.kd0 * self.gain[:, 1:]
            model["actuator_gainprm"][:, self.acts, 0] = self.kp
            model["actuator_biasprm"][:, self.acts, 1], model["actuator_biasprm"][:, self.acts, 2] = -self.kp, -self.kd
        # the hand's mount, jittered, and the row's joint and pen state in it
        jitter = (2 * torch.rand(n, 3, device=dev) - 1) * math.radians(3.0) * s
        root_wxyz = quaternion_multiply(axis_angle_to_quaternion(jitter), self.mount_wxyz.expand(n, 4))
        self.root_wxyz = torch.where(m1, root_wxyz, self.root_wxyz)
        rot = quaternion_to_matrix(self.root_wxyz)
        r = self.row
        pen_pos = self.root_pos + _rotate(rot, lib["pen_pos"][r])
        pen_wxyz = quaternion_multiply(self.root_wxyz, lib["pen_wxyz"][r])
        vel = torch.cat([_rotate(rot, lib["pen_vel"][r, :3]), _rotate(rot, lib["pen_vel"][r, 3:])], -1)
        self.target = torch.where(m1, lib["q_target"][r], self.target)
        q, qd = lib["q"][r], lib["qd"][r]
        self.sim.reset(wp.from_torch(m))  # after the model's rows, which other engines read here
        self.rig.place(m, self.root_wxyz, q, qd, pen_pos, pen_wxyz, vel)
        self.driver.send_command(self.target)
        self.length, self.sums = torch.where(m, 0, self.length), torch.where(m1, 0.0, self.sums)
        self.goal_count = torch.where(m, 0, self.goal_count)
        self.goal_start = torch.where(m, 0, self.goal_start)
        self.pending |= m
        self.hold = torch.where(m, 0, self.hold)
        self.failure &= ~m
        self.done_success &= ~m
        self.goal_timeout &= ~m
        chain = (torch.rand(n, device=dev) < c.chain_probability) | (self.slice == 2)
        self.chain = torch.where(m, chain, self.chain)
        for name in ("action", "previous_action", "pending_action", "qdd", "tau", "geometry", "group_force", "pulse",
                     "pulse_torque"):  # fmt: skip
            setattr(self, name, torch.where(m1, 0.0, getattr(self, name)))
        self.pulse_left, self.peak = torch.where(m, 0.0, self.pulse_left), torch.where(m, 0.0, self.peak)
        self.previous_qd = torch.where(m1, lib["qd"][r], self.previous_qd)
        truth = torch.cat([lib["pen_pos"][r] - self.rest, lib["pen_axis"][r]], -1)
        self.truth = torch.where(m[:, None, None], truth[:, None], self.truth)
        self.latched = torch.where(m1, self.noisy(truth), self.latched)
        self.age = torch.where(m, 0.0, self.age)
        theta = lib["theta"][r]
        self.theta = torch.where(m, theta, self.theta)
        self.theta_goal = torch.where(m, theta + math.radians(90.0), self.theta_goal)  # a goal: a quarter turn
        self.observed_theta = torch.where(m, theta, self.observed_theta)
        self.flight = torch.where(m, 0, self.flight)
        self.phi = torch.where(m, self.potential(lib["pen_pos"][r]), self.phi)
        self.force, self.torque = torch.where(m1, 0.0, self.force), torch.where(m1, 0.0, self.torque)
        self.q, self.qd, self.pen_vel = (
            torch.where(m1, q, self.q),
            torch.where(m1, qd, self.qd),
            torch.where(m1, vel, self.pen_vel),
        )
        frame = self.frame(self.q, self.qd)
        self.history = torch.where(m[:, None, None], frame[:, None], self.history)

    def noisy(self, truth: torch.Tensor) -> torch.Tensor:
        """Perceived pen position and direction: the episode's bias and noise, scaled by the strength."""
        s = self.strength
        noise = torch.randn_like(truth)
        position = truth[:, :3] + (self.bias + noise[:, :3] * 0.001) * s
        direction = torch.nn.functional.normalize(truth[:, 3:] + noise[:, 3:] * math.radians(2.0) * s, dim=-1)
        return torch.cat([position, direction], -1)

    def potential(self, position: torch.Tensor) -> torch.Tensor:
        """Shaping potential: half the progress toward the goal, half the pen's centring over the rest centre."""
        delta = math.radians(90.0)
        progress = (self.theta - (self.theta_goal - delta)) / delta
        centring = 1.0 - (position[:, 1:] - self.rest[1:]).norm(dim=-1) / 0.03
        return 0.5 * progress.clamp(-0.5, 1.0) + 0.5 * centring.clamp(-0.5, 1.0)

    def remaining(self, theta: torch.Tensor) -> torch.Tensor:
        return ((self.theta_goal - theta) / math.radians(90.0)).clamp(-1, 2)

    def record(self, mask: torch.Tensor, success: torch.Tensor):
        """SGS: append the masked worlds' first-goal outcomes to their rows' ring buffers (duplicates in order)."""
        size, h = len(self.lib["q"]), self.config.sgs_history
        key = torch.where(mask, self.row, size)
        order = torch.sort(key, stable=True).indices
        key, ranked = key[order], success[order]
        index = torch.arange(len(key), device=self.device)
        first = torch.ones_like(mask)
        first[1:] = key[1:] != key[:-1]
        rank = index - torch.where(first, index, 0).cummax(0).values
        totals = torch.zeros(size + 1, dtype=torch.long, device=self.device).scatter_add_(0, key, torch.ones_like(key))
        keep = (rank >= totals[key] - h) & (key < size)
        slot = (self.cursor[key] + rank) % h
        self.outcomes[torch.where(keep, key, size), slot] = torch.where(keep, ranked, 0.0)
        self.outcomes[size] = 0
        self.cursor = (self.cursor + totals) % h
        self.count = (self.count + totals).clamp(max=h)
        self.pending &= ~mask
        for name, k in (("sgs", 0), ("uniform", 1), ("canonical", 2)):
            sel = mask & (self.slice == k)
            self.log[f"first_goal_{name}"] = torch.stack([(success * sel).sum(), sel.sum()]) + self.log.get(
                f"first_goal_{name}", torch.zeros(2, device=self.device)
            )

    def frame(self, q: torch.Tensor, qd: torch.Tensor, clean: bool = False) -> torch.Tensor:
        """One observation frame: joints, their speeds / 10, target gaps, the action and the perceived pen."""
        s = 0.0 if clean else self.strength
        q_obs = q + torch.randn_like(q) * 0.005 * s
        qd_obs = qd + torch.randn_like(qd) * 0.1 * s
        observed, age = (self.truth[:, 0], torch.zeros_like(self.age)) if clean else (self.latched, self.age)
        theta = self.theta if clean else self.observed_theta
        perceived = [
            observed[:, :3] / 0.03,
            observed[:, 3:],
            self.remaining(theta)[:, None],
            age[:, None] / 0.1,
            torch.ones_like(age)[:, None],  # the spin direction: always +1
        ]
        return torch.cat([q_obs, qd_obs / 10, self.target - q_obs, self.action, *perceived], -1)

    def policy(self, env: Env) -> torch.Tensor:
        """The last 3 noisy frames: `Observation(Spin.policy)`."""
        return self.history.flatten(1)

    def critic(self, env: Env) -> torch.Tensor:
        """The critic's clean frame with the privileged state: `Observation(Spin.critic)`."""
        rot = quaternion_to_matrix(self.root_wxyz).transpose(-1, -2)
        vel = torch.cat([_rotate(rot, self.pen_vel[:, :3]), _rotate(rot, self.pen_vel[:, 3:]) / 10], -1)
        truth = self.truth[:, 0]
        elapsed = (self.length - self.goal_start).float() / self.goal_steps
        physics = torch.stack([self.friction, self.mass / self.pen_mass, self.gain[:, 0], self.gain[:, 1]], -1)
        gravity = _rotate(rot, self.down.expand(self.num_envs, 3))
        privileged = [
            truth[:, :3] / 0.03, truth[:, 3:], vel, self.group_force.clamp(max=5.0), physics,
            torch.full_like(self.friction, 1.0)[:, None], self.remaining(self.theta)[:, None], (self.com / 0.04)[:, None],
            self.torque / 0.002, elapsed[:, None], self.latency.float()[:, None], self.force / 0.05,
            gravity, self.delay.float()[:, None] / 2, self.bias / 0.002,
            torch.zeros_like(self.friction)[:, None], self.action * 0, self.geometry.clamp(-5, 5),
            self.hold.float()[:, None], self.tau.clamp(-3, 3),
        ]  # fmt: skip
        return torch.cat([self.frame(self.q, self.qd, clean=True), *privileged], -1)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The joint targets moved by `action / 12` (one step late with latency); the pen's pushes during the step."""
        n, dev, s, dt = self.num_envs, self.device, self.strength, self.dt
        clipped = action.clone()  # the env's buffer, which it overwrites in place
        effective = torch.where(self.latency[:, None], self.pending_action, clipped)
        self.pending_action, self.previous_action, self.action = clipped, self.action, clipped
        self.target = (self.target + (1 / 12) * effective).clamp(self.lower, self.upper)
        # force and torque pulses on the pen: every 1.5-4 s for 50-100 ms
        self.next_pulse, self.pulse_left = self.next_pulse - dt, self.pulse_left - dt
        due = self.next_pulse <= 0
        direction = torch.nn.functional.normalize(torch.randn(n, 3, device=dev), dim=-1)
        self.pulse = torch.where(due[:, None], direction * torch.rand(n, 1, device=dev) * 0.05 * s, self.pulse)  # N
        self.pulse_left = torch.where(due, 0.05 + 0.05 * torch.rand(n, device=dev), self.pulse_left)
        self.next_pulse = torch.where(due, 1.5 + 2.5 * torch.rand(n, device=dev), self.next_pulse)
        direction = torch.nn.functional.normalize(torch.randn(n, 3, device=dev), dim=-1)
        torque = direction * torch.rand(n, 1, device=dev) * 0.001 * s  # N m
        self.pulse_torque = torch.where(due[:, None], torque, self.pulse_torque)
        on = (self.pulse_left > 0)[:, None]
        self.force, self.torque = self.pulse * on, self.pulse_torque * on
        self.sim.data.torch.xfrc_applied[:, self.rig.pen] = torch.cat([self.force, self.torque], -1)
        return self.target

    def step(self, env: Env):
        """Score the step the physics just ran: goals, failures, the perception, the rewards and the history."""
        n, dev, s, rig = self.num_envs, self.device, self.strength, self.rig
        delta, dt = math.radians(90.0), self.dt
        per_link = rig.pen_contacts()  # (worlds, physics steps, links) normal forces
        # the servos' torque in the last physics step (the critic's), from the joints at its start
        last = rig.sim.data.torch.substep_sensordata[-rig.every]
        j = len(self.hand.joint_names)
        q, qd = last[:, rig.q : rig.q + j], last[:, rig.qd : rig.qd + j]
        self.tau = (self.kp * (self.target - q) - self.kd * qd).clamp(-self.effort, self.effort)
        self.length = self.length + 1
        q, qd, pen_pos, pen_wxyz, pen_vel = rig.pen_state()
        state = torch.cat([q, qd, pen_pos, pen_wxyz, pen_vel], -1)
        diverged = ~torch.isfinite(state).all(-1)  # MuJoCo's soft contacts can blow up: back to the row's state, lost
        lib, r, m1 = self.lib, self.row, diverged[:, None]
        rot = quaternion_to_matrix(self.root_wxyz)
        row = (lib["q"][r], lib["qd"][r], self.root_pos + _rotate(rot, lib["pen_pos"][r]),
               quaternion_multiply(self.root_wxyz, lib["pen_wxyz"][r]),
               torch.cat([_rotate(rot, lib["pen_vel"][r, :3]), _rotate(rot, lib["pen_vel"][r, 3:])], -1))  # fmt: skip
        q, qd, pen_pos, pen_wxyz, pen_vel = (
            torch.where(m1, a, b) for a, b in zip(row, (q, qd, pen_pos, pen_wxyz, pen_vel))
        )
        rig.place(diverged, self.root_wxyz, q, qd, pen_pos, pen_wxyz, pen_vel)
        per_link = torch.where(diverged[:, None, None], 0.0, per_link)
        self.q, self.qd, self.pen_vel = q, qd, pen_vel
        inv = quaternion_to_matrix(self.root_wxyz).transpose(-1, -2)  # the pen in the palm frame
        position = _rotate(inv, pen_pos - self.root_pos)
        direction = _rotate(inv, quaternion_to_matrix(pen_wxyz)[..., 2])
        linear, angular = _rotate(inv, pen_vel[:, :3]), _rotate(inv, pen_vel[:, 3:])
        self.roll = (angular * direction).sum(-1)
        groups = torch.zeros(n, 6, device=dev).index_add_(1, self.group, per_link.amax(1))
        supported = (groups > 0.01).sum(-1) >= 2
        self.theta = _unwrap(self.theta, torch.atan2(direction[:, 2], direction[:, 1]), angular[:, 0] * dt)
        self.tilt = torch.asin(direction[:, 0].abs().clamp(max=1.0))
        self.rel = position - self.rest
        h, dy, dz = self.rel.unbind(-1)
        self.speed = linear.norm(dim=-1)
        in_box = (h >= -0.015) & (h <= 0.06) & (dy.abs() <= 0.04) & (dz.abs() <= 0.04)
        in_box &= self.tilt <= math.radians(35.0)
        error = self.theta - self.theta_goal
        good = (error >= -math.radians(15.0)) & in_box & supported
        good &= self.speed <= 0.1
        self.hold = torch.where(good, self.hold + 1, 0)
        self.peak = per_link.sum(-1).amax(-1)
        airborne = self.peak < 0.01
        self.flight = torch.where(airborne & (self.length > 2), self.flight + 1, 0)
        x, y, zz = position.unbind(-1)
        thumb, pinky, wrist, tips, below, up = 0.08, -0.07, 0.01, 0.17, -0.01, 0.15  # the pen centre's palm-frame box
        reasons = torch.stack([y > thumb, y < pinky, zz < wrist, zz > tips, x < below, x > up,
                               self.tilt > math.radians(60.0), self.flight > 1], -1)  # fmt: skip
        failed = reasons.any(-1) | diverged
        success = (self.hold >= 1) & ~failed
        phi = self.potential(position)
        phi_delta = torch.where(failed, -self.phi, phi - self.phi)
        self.phi = phi
        self.record(success & self.pending, torch.ones(n, device=dev))
        advance = success & self.chain
        self.done_success = success & ~advance
        self.theta_goal = torch.where(advance, self.theta_goal + delta, self.theta_goal)
        self.goal_start = torch.where(advance, self.length, self.goal_start)
        self.hold = torch.where(advance, 0, self.hold)
        self.phi = torch.where(advance, self.potential(position), self.phi)
        self.goal_count = self.goal_count + success.long()
        self.goal_timeout = self.length - self.goal_start >= self.goal_steps
        self.qdd, self.previous_qd = (qd - self.previous_qd) / dt, qd
        self.group_force = torch.zeros(n, 6, device=dev).index_add_(1, self.group, per_link[:, -1])
        self.geometry = torch.stack([dy / 0.03, dz / 0.03, h / 0.03, self.tilt / 0.5], -1)
        self.failure = failed
        # the perception: a latched, delayed, noisy pen pose every 2 steps
        self.truth = torch.cat([torch.cat([position - self.rest, direction], -1)[:, None], self.truth[:, :-1]], 1)
        tick = (self.length + self.phase) % 2 == 0 if s > 0 else torch.ones_like(failed)
        fresh = self.noisy(self.truth[torch.arange(n, device=dev), self.delay])
        self.latched = torch.where(tick[:, None], fresh, self.latched)
        self.age = torch.where(tick, self.delay.float() * dt, self.age + dt)
        observed = _unwrap(self.observed_theta, torch.atan2(self.latched[:, 5], self.latched[:, 4]))
        self.observed_theta = torch.where(tick, observed, self.observed_theta)
        penalties = {
            "action_magnitude": self.action.square().sum(-1),
            "action_rate": (self.action - self.previous_action).square().sum(-1),
            "joint_velocity": qd.square().sum(-1), "joint_acceleration": (self.qdd * 0.01).square().sum(-1),
            "pen_force": (self.peak - 1.5).clamp(min=0).square(), "pen_speed": (self.speed - 0.15).clamp(min=0).square(),
            "pen_roll": (self.roll.abs() - 1.0).clamp(min=0).square(),
        }  # fmt: skip
        rewards = {"success": success.float(), "failure": failed.float(), "progress": phi_delta,
                   **{k: v.clamp(max=1e4) for k, v in penalties.items()}}  # fmt: skip
        weighted = torch.stack([w * dt * rewards[k] for k, w in REWARDS], -1)
        terminated = failed | self.done_success
        self.time_out = (self.length >= self.max_steps) | (self.goal_timeout & ~terminated)
        done = terminated | self.time_out
        canonical = done & (self.slice == 2)
        self.sums = self.sums + weighted
        # full spins (`full_spin_success`): canonical episodes of 4 goals
        stats = torch.stack([done.sum(), (self.goal_count * done).sum(), (failed & done).sum(), canonical.sum(),
                             (canonical & (self.goal_count >= 4)).sum(), (self.length * done).sum(),
                             *(self.sums * done[:, None]).sum(0)]).float()  # fmt: skip
        self.log["episodes"] = stats + self.log.get("episodes", torch.zeros_like(stats))
        self.history = torch.cat([self.history[:, 1:], self.frame(q, qd)[:, None]], 1)
        self.rewards = rewards

    def reward(self, env: Env, name: RewardName) -> torch.Tensor:
        """The step's reward `name`, before its weight: `Reward(Spin.reward, weight=..., name=...)`."""
        return self.rewards[name]

    def ended(self, env: Env) -> torch.Tensor:
        """The pen was lost, or the last goal was reached."""
        return self.failure | self.done_success

    def timed_out(self, env: Env) -> torch.Tensor:
        """The episode's or the goal's time ran out."""
        return (self.length >= self.max_steps) | self.goal_timeout

    def stats(self) -> Dict[str, float]:
        """Episode statistics since the last call: goals per episode, lost and full-spin fractions, first goals."""
        out = {}
        e = self.log.pop("episodes", None)
        if e is not None:
            e = e.tolist()
            k = max(e[0], 1)
            out.update(episode_return=sum(e[6:]) / k, episode_length=e[5] / k, goals=e[1] / k, lost=e[2] / k,
                       full_spin=e[4] / max(e[3], 1))  # fmt: skip
            out.update(
                {f"reward_{name}": v / k / 8.0 for (name, _), v in zip(REWARDS, e[6:])}  # per second of an episode
            )
        for name in ("sgs", "uniform", "canonical"):
            f = self.log.pop(f"first_goal_{name}", None)
            if f is not None:
                out[f"first_goal_{name}"] = f[0].item() / max(f[1].item(), 1)
        return out


PEN_SPIN = EnvConfig(
    num_envs=4096,
    dt=12 / 240,  # 12 steps of 240 Hz physics
    scene=Build(build_scene, task=PenSpinConfig()),
    devices={"hand": _hand_driver},
    actions=Action(Spin.targets, device="hand", clip=1.0),
    observations={"policy": [Observation(Spin.policy)], "critic": [Observation(Spin.critic)]},
    components={"rig": Rig, "action": Spin},
    rewards={name: Reward(Spin.reward, weight=weight, name=name) for name, weight in REWARDS},
    terminations={"ended": Termination(Spin.ended), "timeout": Termination(Spin.timed_out, time_out=True)},
    resets={"start": Reset(Spin.start)},
)
"""The defaults: 4096 worlds of `pen250`, palm up, Sharpa; set `task.library` in `Build(build_scene, task=task)`."""
PEN_SPIN_PHYSX = replace(
    PEN_SPIN, physics=PhysXConfig(position_iterations=16, velocity_iterations=1, contact_offset=0.0005)
)
"""On PhysX: 16 and 1 solver iterations (not the scene's 100), 0.5 mm offsets."""
PEN_RIG = EnvConfig(
    num_envs=4096,
    dt=PEN_SPIN.dt,
    scene=Build(build_scene, task=PenSpinConfig()),
    devices=PEN_SPIN.devices,
    actions=Action(mdp.raw_action, device="hand"),
    observations={},
    components={"rig": Rig},
)
"""The hand and the pen alone, placed by hand: the reset library's generator steps it."""


def _hand_links() -> List[Dict[str, Any]]:
    """The URDF's hand from its palm, breadth first: each link's parent joint, pose in the palm, inertia and meshes."""
    # drives per joint kind: stiffness N m/deg, damping N m s/deg, armature kg m^2, friction N m, deg/s
    calibrations = {
        "thumb_CMC_FE": (0.12138, 0.004206, 0.0032, 0.132, 678.426), "thumb_CMC_AA": (0.2304, 0.0078826, 0.0032, 0.132, 678.426),
        "thumb_MCP_FE": (0.083078, 0.003194, 0.00265, 0.104, 921.14), "thumb_MCP_AA": (0.11557, 0.00363, 0.00265, 0.104, 921.14),
        "MCP_FE": (0.083078, 0.003194, 0.00265, 0.104, 921.14), "MCP_AA": (0.11557, 0.00363, 0.00265, 0.104, 921.14),
        "IP": (0.01584, 0.000698, 0.00061, 0.02476, 665.6805), "PIP": (0.01584, 0.000698, 0.00061, 0.02476, 665.6805),
        "DIP": (0.01578, 0.00055, 0.00042, 0.000418, 840.2969), "CMC": (0.02409, 0.000685, 0.00012, 0.013, 2009.6014),
    }  # fmt: skip
    rel = "robots/robot_description/assembly/xarm7_sharpa/xarm7_sharpa_right.urdf"
    import trimesh

    from robokit.assets import fetch

    urdf = fetch([rel, "robots/robot_description/assembly/xarm6_sharpa/meshes/sharpa/*.STL"]) / rel
    xml = ET.parse(urdf).getroot()
    nodes, children = {link.get("name"): link for link in xml.findall("link")}, {}
    for j in xml.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    palm = {"name": "right_hand_C_MC", "parent": None, "joint": None, "origin": np.eye(4), "pose": np.eye(4)}
    links: List[Dict[str, Any]] = [palm]
    for link in links:
        for j in children.get(link["name"], []):
            limit, origin = j.find("limit"), _transform(j.find("origin"))
            joint = None
            if j.get("type") == "revolute":  # every axis is the URDF's z
                kind = j.get("name").removeprefix("right_")
                calibration = calibrations.get(kind) or calibrations[kind.split("_", 1)[1]]
                joint = {"name": j.get("name"), "lower": float(limit.get("lower", "0")), "upper": float(limit.get("upper", "0")),
                         "effort": float(limit.get("effort", "0")), "calibration": calibration}  # fmt: skip
            name = j.find("child").get("link")
            links.append(
                {"name": name, "parent": link["name"], "joint": joint, "origin": origin, "pose": link["pose"] @ origin}
            )
    for link in links:
        node = nodes[link["name"]]
        inertial = node.find("inertial")
        t, i = _transform(inertial.find("origin")), {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
        tensor = np.array(
            [[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]]
        )
        link.update(
            mass=float(inertial.find("mass").get("value", "0")), com=t[:3, 3], inertia=t[:3, :3] @ tensor @ t[:3, :3].T
        )
        link["meshes"] = []
        for collision in node.findall("collision"):
            mesh = trimesh.load(
                (urdf.parent / collision.find("geometry/mesh").get("filename", "")).resolve(), force="mesh"
            )
            mesh.apply_transform(_transform(collision.find("origin")))
            link["meshes"].append((mesh.vertices.astype(np.float32), mesh.faces))
    collidable = {link["name"] for link in links if link["meshes"]}
    parents = {link["name"]: link["parent"] for link in links}
    for link in (
        links
    ):  # massless joint carriers separate collidable links: each is filtered from its nearest collidable ancestor
        up = parents[link["name"]]
        while up is not None and up not in collidable:
            up = parents[up]
        link["filtered"] = up if link["meshes"] else None
    return links


def _transform(node: Any) -> np.ndarray:
    """A URDF origin's transform: its `xyz` and `rpy` (z y x)."""
    from robokit.xform.numpy import euler_angles_to_matrix

    t = np.eye(4)
    if node is not None:
        t[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = euler_angles_to_matrix(np.fromstring(node.get("rpy", "0 0 0"), sep=" "), "sxyz")  # URDF: z y x
    return t


def scene_spec(
    pen: str = "pen250", mount: str = "palm_up", friction: float = 0.6, physics_hz: int = 240, hand: str = "sharpa"
) -> mujoco.MjSpec:
    """One world built for Newton (hulls, PD servos, the pen), with the task's sensors."""
    from scipy.spatial import ConvexHull  # noqa: TID251  (Newton's hull: qhull "Qt TA60", which MuJoCo's differs from)

    from robokit.sim import mjcf_scene

    if "mjSENS_CONTACT" not in mujoco.mjtSensor.__members__:
        raise RuntimeError("Pen Spin needs MuJoCo contact sensors")
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    o = spec.option
    o.timestep, o.integrator, o.cone = (
        1 / (2 * physics_hz),
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        mujoco.mjtCone.mjCONE_ELLIPTIC,
    )
    o.impratio, o.tolerance, o.ls_tolerance, o.ccd_tolerance, o.iterations, o.ls_iterations = (
        10,
        1e-6,
        0.01,
        1e-6,
        100,
        50,
    )
    if "mjDSBL_MULTICCD" in mujoco.mjtDisableBit.__members__:  # before MuJoCo 3.8, multi-CCD is opt-in, so off
        o.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    o.gravity = (0.0, 0.0, -9.81)
    o.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE  # equal results up to rounding, 1.2x faster here than dense
    bodies, model = {}, _hand_model(hand)
    if hand != "sharpa":  # another hand, its MJCF's, on a mocap mount where Sharpa's palm is, as `_hand_model` puts it
        other = end_effectors.hand_module(hand)
        child = end_effectors.dex_spec(other)
        child.option = spec.option  # the task's
        for g in [g for g in child.geoms if not (g.contype or g.conaffinity)]:
            child.delete(g)
        used = {g.meshname for g in child.geoms}
        for m in [m for m in child.meshes if m.name not in used]:
            child.delete(m)
        for g in child.geoms:  # as Sharpa's: the hand's friction rules the pen's contacts
            g.condim, g.priority, g.friction, g.gap = 4, 1, (friction, friction * 0.002, 1e-4), 0.0005
        root = child.body(other.DEX_ROOT_RIGHT)  # its own pose dropped: `MOVED` put it at the frame
        root.pos, root.quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        body = spec.worldbody.add_body(
            name="mount", pos=(0, 0, HAND.mount_height), quat=HAND.mount_wxyz(mount), mocap=True
        )
        body.add_frame(pos=model.root[:3], quat=model.root[3:]).attach_body(root, "", "")
    for link in _hand_links() if hand == "sharpa" else ():
        if link["parent"] is None:  # the mount: a mocap body
            body = spec.worldbody.add_body(
                name=link["name"], pos=(0, 0, HAND.mount_height), quat=HAND.mount_wxyz(mount), mocap=True
            )
        else:
            t = link["origin"]
            body = bodies[link["parent"]].add_body(name=link["name"], pos=t[:3, 3], quat=_mujoco_quat(t))
        bodies[link["name"]] = body
        body.explicitinertial, body.mass, body.ipos = True, link["mass"], link["com"]
        i, eig = link["inertia"], np.linalg.eigvalsh(link["inertia"])
        if eig[0] < max(1e-6 * eig[2], 1e-10):  # Newton's positive-definite correction (the massless fingertips)
            i = i + (max(1e-6 * eig[2], 1e-10) - eig[0] + 1e-6) * np.eye(3)
        body.fullinertia = [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]
        j = link["joint"]
        if j:
            kp, kd, armature, frictionloss, _ = j["calibration"]
            body.add_joint(name=j["name"], axis=(0, 0, 1), range=(j["lower"], j["upper"]), armature=armature,
                           frictionloss=frictionloss, actfrcrange=(-j["effort"], j["effort"]), actfrclimited=True)  # fmt: skip
            kp, kd = kp * 180 / math.pi, kd * 180 / math.pi  # per degree to per radian
            spec.add_actuator(name=j["name"], target=j["name"], trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[kp] + [0] * 9,
                              biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0.0, -kp, -kd] + [0] * 7)  # fmt: skip
        for k, (vertices, _) in enumerate(link["meshes"]):  # Newton's hull: qhull with at most 64 vertices
            hull = ConvexHull(vertices.astype(np.float64), qhull_options="Qt TA60")
            mesh = spec.add_mesh(name=f"{link['name']}_{k}", uservert=vertices[np.unique(hull.simplices)].flatten())
            c = 1.2 if "elastomer" in link["name"] else 1.0
            body.add_geom(name=f"{link['name']}_{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, condim=4,
                          priority=1, friction=(friction * c, friction * c * 0.002, 1e-4), gap=0.0005)  # fmt: skip
        if link["filtered"] and link["filtered"] != link["parent"]:
            spec.add_exclude(bodyname1=link["filtered"], bodyname2=link["name"])
    spec_pen = PENS[pen]
    body = spec.worldbody.add_body(name="pen", pos=(0.10, 0.0, HAND.mount_height + 0.08))
    body.add_freejoint(name="pen")
    r = spec_pen["radius"]
    body.add_geom(name="pen", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(r, spec_pen["length"] / 2 - r, 0), mass=spec_pen["mass"],
                  condim=3, friction=(friction, 0.005, 1e-4), gap=0.001)  # fmt: skip
    for kind, prefix in ((mujoco.mjtSensor.mjSENS_JOINTPOS, "q"), (mujoco.mjtSensor.mjSENS_JOINTVEL, "qd")):
        for name in model.joint_names:
            spec.add_sensor(name=f"{prefix}_{name}", type=kind, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=name)
    for link in model.contact_links:  # the pen's one contact with each link (no multi-contact): its force, normal first
        body = mujoco.mjtObj.mjOBJ_BODY
        mjcf_scene.build_contact_sensor(spec, f"pen_{link}", (body, link), (body, "pen"), data=("force",))
    spec.add_numeric(name="contact_sensor_maxmatch", data=[1])  # MuJoCo Warp's contacts a sensor matches
    return spec


def _mujoco_quat(t: np.ndarray) -> Tuple[float, float, float, float]:
    """The wxyz quaternion of a transform's rotation."""
    from robokit.xform.numpy import matrix_to_quaternion

    w, x, y, z = matrix_to_quaternion(t[:3, :3]).tolist()
    return (w, x, y, z)


__all__ = ["PEN_RIG", "PEN_SPIN", "PEN_SPIN_PHYSX", "Hand", "PenSpinConfig", "Rig", "Spin", "build_scene", "scene_spec"]
