# pyright: reportArgumentType=false
"""Screwdriver: a palm-down hand (`end_effectors.NAMES`) twirls a screwdriver to drive a slotted screw; its configs."""

import copy
import functools
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import warp as wp

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.assets.robots.end_effectors import sharpa_hand
from robokit.costs import ContactCost, ControlCost, SensorCost, StateCost, SupportCost
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.optimizer import ResidualCost
from robokit.opt.var_values import VarValues, VectorVar
from robokit.sim import Sim, SimDriver, build_sim, mjcf_scene


@dataclass(frozen=True)
class Twirl:
    """The twirl's goals, pace and finger timing, its stop on a tilt, the tips' press and the references' length."""

    quarter: float = np.pi / 2  # goals every quarter turn up to 2.25 turns: the one after next past the screw's angle
    goals: int = 9
    period: float = 1.5  # thumb, middle push in turn for 60% of every 1.5 s; a quarter per 1.2 s at most
    duty: float = 0.6
    pace: float = 1.2
    hold: float = 4.0  # while the tool tilts over 4 deg (until back under 3), the twirl stops and the fingers right it
    # the fingertips aim 1 mm below where they first held the handle, pressing the blade into the slot
    press: float = 0.001
    steps: int = 3001  # the references' rows: 30 s of 10 ms steps


@dataclass(frozen=True)
class Grip:
    """The Sharpa's tripod grip solved at the start, and its ring and pinky's curl."""

    # per tip: driver geom, height mm, angle deg, radius mm, gap mm and pad point mm
    at: Dict[str, Tuple[str, float, float, int, float, List[float]]] = field(
        default_factory=lambda: {
            "thumb": ("handle", 82.173, -130.83, 8, -4.411, [26.466, 6.138, 6.444]),
            "index": ("handle", 80.065, 85.14, 8, 0.386, [22.121, -2.476, 5.163]),
            "middle": ("handle", 79.515, -13.17, 8, 0.097, [21.882, -1.922, -5.702]),
        }
    )
    curl: List[float] = field(
        default_factory=lambda: [1.1, 0.15, 1.2, 0.8, 0.15, 1.0, 0.33, 1.1, 0.7]
    )  # loosely curled
    tips: Tuple[str, ...] = ("thumb", "index", "middle")  # the fingertips that twist the handle


@dataclass(frozen=True)
class Layout:
    """The Sharpa root's pose, the screw head's top above the floor and its slot's depth, and the fingers' skin, m."""

    root_pos: List[float] = field(default_factory=lambda: [-0.0682, -0.0790, 0.2779])
    root_quat: List[float] = field(default_factory=lambda: [0.6182, -0.2554, 0.7151, 0.2030])
    head: float = 0.0973
    slot: float = 0.0013
    skin: float = 0.001


TWIRL, GRIP, LAYOUT = Twirl(), Grip(), Layout()


class _Key(Enum):
    FINGER = 0


class _MissCost(ResidualCost):
    """A NumPy residual of finger `f`'s joints `rows`, its Jacobian by finite differences, for LM on the CPU."""

    residual_weight, var_key, dim = None, _Key.FINGER, 7

    def __init__(self, cpu: Sim, grasp: np.ndarray, rows: List[int], f: str):
        model, (geom, z, angle, r, gap, pad) = cpu.mjm, GRIP.at[f]
        a, self.cpu, self.grasp, self.rows = np.radians(angle), cpu, grasp, rows
        self.qpos, self.xpos, self.xmat = (getattr(cpu.data, k).numpy()[0] for k in ("qpos", "xpos", "xmat"))
        self.tip, self.driver = model.geom(f"right_{f}_fingertip_collision").id, model.geom(geom).id
        self.tool, self.target = model.body("tool").id, np.r_[r * np.cos(a), r * np.sin(a), z, gap, pad] / 1000
        self.pad = model.geom_bodyid[self.tip]

    @property
    def residual_dim(self) -> int:
        return self.dim

    def miss(self, x: np.ndarray) -> np.ndarray:
        """The tip's point on the driver (its frame), gap and pad point, mm off."""
        xpos, xmat, tool = self.xpos, self.xmat, self.tool
        self.qpos[: len(self.grasp)] = self.grasp
        self.qpos[self.rows] = x
        self.cpu.kinematics()
        g, ft = self.cpu.geom_distance(self.tip, self.driver, 1.0)
        on_pad = xmat[self.pad].T @ (ft[:3] - xpos[self.pad])
        return 1000 * (np.r_[xmat[tool].T @ (ft[3:] - xpos[tool]), g, on_pad] - self.target)

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        out = wp.zeros((1, self.dim), dtype=float, device="cpu") if out_residual is None else out_residual
        out.numpy()[0, row_offset : row_offset + self.dim] = self.miss(var_values.get(_Key.FINGER).x.numpy()[0])
        return out

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        x = var_values.get(_Key.FINGER).x.numpy()[0].astype(np.float64)
        out = wp.zeros((1, self.dim, len(x)), dtype=float, device="cpu") if out_jacobian is None else out_jacobian
        e = self.miss(x)
        J = [(self.miss(x + 1e-5 * (np.arange(len(x)) == k)) - e) / 1e-5 for k in range(len(x))]
        out.numpy()[0, row_offset : row_offset + self.dim] = np.stack(J, 1)
        return out


@functools.lru_cache(maxsize=None)
def _transferred(hand: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The root's position, orientation and joints of the Sharpa's settled grip on `hand`, tips and knuckles on its."""
    moved = {
        "wuji": ((-0.06984990373365096, -0.08125458877446806, 0.29126226405739125), (0.3275935169679787, -0.2778491507656041, -0.5514221774349044, 0.7151334975319869), (0.9921426801021489, -0.6243623505360669, 0.4588962403004899, 0.3007007811371878, 0.8904733879319214, -0.1977995425941685, 0.6047953903998948, 0.34131813093567565, 1.0882325508059778, -0.0016119374062413486, 0.547383240621548, 0.2781578822263029, 1.1248098492918088, 0.17943448606377135, 1.0637745066451156, 0.5679705814676694, 1.075021671170836, 0.28545947217607814, 0.782857585895302, 0.44146927964716376)),
        "xhand": ((-0.07173200117792011, -0.08898922491423347, 0.290561940608419), (0.30552553541821686, -0.2772007103670783, -0.5748187182942844, 0.7066805179696942), (1.2053187532729193, 0.9564920937716928, 0.41395217207574436, 0.175, 1.0697965411885741, 0.5744230374784689, 1.114774068165254, 0.6928631639772205, 1.406137567815171, 1.32554709031761, 1.441563054044158, 0.9340853828360915)),
        "leap": ((-0.056674951223618195, -0.07436358242458252, 0.2948381626932258), (0.6489537013626678, -0.26201553804448835, 0.6919742243566973, 0.17714012571096924), (0.4684065664023591, -0.8365259289148526, 1.0749615878181622, 0.9561267242916074, 0.6503746811030537, -0.771087120531007, 0.6946042220952222, 1.2028877774782814, 1.2596840002664975, -1.047, 0.21977880848498899, 1.5069026044748024, 0.8362950601239163, 0.7158909389705258, 0.7711552389346252, 0.9513212321367615)),
    }  # fmt: skip
    pos, quat, q = (np.array(x) for x in moved[hand])
    return pos, quat, q


def build_spec(hand: str = "sharpa") -> mujoco.MjSpec:
    """The hand palm-down over a screw in a block, a screwdriver's blade in its slot (others: the Sharpa's grip)."""
    h = end_effectors.hand_module(hand)
    scene = end_effectors.dex_spec(h, sharpa_hand.MJCF_PATH_RIGHT_FIT if hand == "sharpa" else None)  # fitted capsules
    scene.option.timestep = 0.01
    root = scene.body(h.DEX_ROOT_RIGHT)
    root.pos, root.quat = (LAYOUT.root_pos, LAYOUT.root_quat) if hand == "sharpa" else _transferred(hand)[:2]
    if hand != "sharpa":  # each tip's collision geom nearest its pad, named as the Sharpa's
        model = scene.compile()
        for f in GRIP.tips:
            b = model.body(h.DEX_TIPS_RIGHT[f][0]).id
            mine = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g]]
            g = min(mine, key=lambda g: np.linalg.norm(model.geom_pos[g] - h.DEX_TIPS_RIGHT[f][1]))
            scene.geom(model.geom(g).name).name = f"right_{f}_fingertip_collision"
    for geom in scene.geoms:
        if geom.contype or geom.conaffinity:
            geom.friction = [1.0, 0.005, 1e-4]
            mjcf_scene.defer_contacts(geom)
            geom.solref, geom.solimp[:3] = [0.01, 1.0], [0.99, 0.999, 0.001]
    stiff = {"solref": [0.01, 1.0], "solimp": [0.99, 0.999, 0.001, 0.5, 2]}
    soft = dict(friction=[1.0, 0.005, 1e-4], margin=LAYOUT.skin, **stiff)  # what the fingers touch
    steel = dict(friction=[0.3, 0.005, 1e-4], **stiff)  # blade and slot
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    # an M5 x 0.8 slotted cheese-head screw (8.5 mm head, 1.2 x 1.3 mm slot) in a fixed block
    block = scene.worldbody.add_body(name="block", pos=[0, 0, LAYOUT.head - 0.0173])
    block.add_geom(name="block", type=box, size=[0.02, 0.02, 0.01], contype=2, conaffinity=1, rgba=[0.6, 0.62, 0.66, 1],
                   **soft)  # fmt: skip
    screw = block.add_body(name="screw", pos=[0, 0, 0.0173])  # its frame: the head's top centre, the slot along x
    # the screw turns on a hinge with 0.02 N m of running torque and sinks 0.8 mm a turn on a coupled slide
    screw.add_joint(name="sink", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, -1], limited=True, range=[-0.001, 0.004])
    firm = [0.9999, 0.9999, 0.001, 0.5, 2]  # MuJoCo's default would let the light screw creep
    screw.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, -1], frictionloss=0.02, damping=1e-5,
                    solref_friction=[0.01, 1.0], solimp_friction=firm)  # tightens clockwise seen from above  # fmt: skip
    gold = [0.85, 0.7, 0.3, 1]
    screw.add_geom(name="screw_head", type=cyl, size=[0.00425, 0.001, 0], pos=[0, 0, -LAYOUT.slot - 0.001], mass=0.0012,
                   contype=4, conaffinity=1, rgba=gold, **steel)  # fmt: skip
    for side in (-1, 1):  # the cheeks either side of the slot
        screw.add_geom(name=f"screw_cheek{side + 1}", type=box, size=[0.0035, 0.001825, LAYOUT.slot / 2],
                       pos=[0, side * 0.002425, -LAYOUT.slot / 2], mass=0.0003, contype=4, conaffinity=1, rgba=gold,
                       **steel)  # fmt: skip
    thread = scene.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="turn", name2="sink")  # turn = 2 pi sink / pitch
    thread.data[1], thread.solref, thread.solimp[:3] = 2 * np.pi / 0.0008, [0.01, 1.0], [0.99, 0.999, 0.001]
    # a free 18 g precision screwdriver with a 4 mm blade, a shaft, a handle and a swivel cap
    tool = scene.worldbody.add_body(name="tool", pos=[0, 0, LAYOUT.head - LAYOUT.slot])  # its frame: the blade tip
    tool.add_freejoint(name="tool").damping[0] = 1e-4  # random knocks no longer spin the 18 g tool until it diverges
    tool.add_site(name="tip", size=[1e-4, 0, 0], rgba=[0, 0, 0, 0])
    grey, red = [0.75, 0.76, 0.8, 1], [0.85, 0.15, 0.12, 1]
    tool.add_geom(name="blade", type=box, size=[0.002, 0.0004, 0.002], pos=[0, 0, 0.002], mass=0.0001, contype=8,
                  conaffinity=4, rgba=grey, **steel)  # fmt: skip
    tool.add_geom(name="shaft", type=cyl, size=[0.002, 0.02, 0], pos=[0, 0, 0.024], mass=0.0039, contype=8,
                  conaffinity=7, rgba=grey, **soft)  # fmt: skip
    tool.add_geom(name="handle", type=cyl, size=[0.008, 0.035, 0], pos=[0, 0, 0.079], mass=0.013, contype=8,
                  conaffinity=7, rgba=red, **soft)  # fmt: skip
    cap = tool.add_body(name="cap", pos=[0, 0, 0.114])
    cap.add_joint(name="swivel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=1e-5)
    cap.add_geom(name="cap", type=cyl, size=[0.006, 0.003, 0], pos=[0, 0, 0.003], mass=0.0008, contype=8,
                 conaffinity=7, rgba=[0.15, 0.15, 0.17, 1], **soft)  # fmt: skip
    for actuator in scene.actuators:  # twice the servos' damping, calmer fingers; their speeds, for the plan's cost
        actuator.biasprm[2] *= 2
        scene.add_sensor(name=actuator.name, type=mujoco.mjtSensor.mjSENS_ACTUATORVEL,
                         objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=actuator.name)  # fmt: skip
    for f in GRIP.tips:  # where the thumb, index and middle tips are, for the plan's cost on their height
        scene.add_sensor(name=f, type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY,
                         objname=h.DEX_TIPS_RIGHT[f][0])  # fmt: skip
    for f in GRIP.tips:  # the tips' gaps to the handle
        scene.add_sensor(name=f"gap_{f}", type=mujoco.mjtSensor.mjSENS_GEOMDIST, objtype=mujoco.mjtObj.mjOBJ_GEOM,
                         objname=f"right_{f}_fingertip_collision", reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="handle",
                         cutoff=0.05)  # fmt: skip
    scene.add_sensor(name="turn", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                     objname="turn")  # fmt: skip
    scene.add_sensor(name="up", type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS, objtype=mujoco.mjtObj.mjOBJ_BODY,
                     objname="tool")  # fmt: skip
    scene.add_sensor(name="seat", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tip",
                     reftype=mujoco.mjtObj.mjOBJ_BODY, refname="screw")  # the blade's tip in the screw's frame  # fmt: skip
    return scene


@functools.lru_cache(maxsize=None)
def _build_start(hand: str = "sharpa") -> Tuple[mujoco.MjModel, mujoco.MjModel, Dict[str, np.ndarray], np.ndarray]:
    """The model, the planning model and the start settled on C MuJoCo: fingers closed on the held tool; commands."""
    scene, h = build_spec(hand), end_effectors.hand_module(hand)
    scene.add_numeric(name="screwdriver/hand", data=[end_effectors.NAMES.index(hand)])  # the components' hand
    model = scene.compile()
    plan = scene.copy()  # planned on the capsules (else all the hand), the screwdriver, screw and block
    plan.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD  # box-box as a primitive, not convex
    box = mujoco.mjtGeom.mjGEOM_BOX
    plan.geom("screw_head").type, plan.geom("screw_head").size = box, [0.00425, 0.00425, 0.001]  # blade on it: box-box
    capsules = any(g.type == mujoco.mjtGeom.mjGEOM_CAPSULE for g in plan.geoms)
    for geom in plan.geoms:
        kept = geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE or geom.name.endswith("VL_fit") or not capsules  # links
        if not kept and not geom.name.startswith(("screw", "block", "blade", "shaft", "handle", "cap")):
            geom.contype = geom.conaffinity = 0
    # --- the fingers close on the screwdriver for 1 s while it is held seated (heavy, no gravity), then free ---
    cpu, heavy = build_sim(model, "mujoco", 1, cpu_state=True), copy.copy(model)  # the fits' poses and distances
    qpos = cpu.data.qpos.numpy()[0]  # a live view: `cpu.kinematics()` reads it
    grasp = np.r_[[0.5] * 13, GRIP.curl] if hand == "sharpa" else _transferred(hand)[2]
    tool_b = model.body("tool").id
    n, act = len(grasp), model.actuator_trnid[:, 0]  # the hand's joints; each actuator's
    lms = (("thumb", [0, 1, 2, 3, 4]), ("index", [5, 6, 7, 8]), ("middle", [9, 10, 11, 12])) if hand == "sharpa" else ()
    for f, rows in lms:  # LM on each finger's joints
        lo, hi = model.jnt_range[rows].T
        lm = LMOptimizerConfig(max_iter=60, lm_lambda=1.0).build([_MissCost(cpu, grasp, rows, f)], "cpu")
        x = VectorVar(wp.array(grasp[rows][None], dtype=float, device="cpu"), max_step=0.2)
        grasp[rows] = np.clip(lm.solve(VarValues.from_var(x, _Key.FINGER))[0].get(_Key.FINGER).x.numpy()[0], lo, hi)
    hold = grasp[act]
    if hand == "sharpa":
        hold[[3, 5, 9, 7, 8, 11, 12]] += [0.1, 0.1, 0.1, 0.15, 0.15, 0.15, 0.15]  # the commands press the tips onto it
        hold[[6, 10]] += [-0.05, 0.05]  # and hold the index and middle a little apart
    else:  # as the Sharpa's: thumb past its base 0.1, index and middle flexion 0.1 and past it 0.15; apart by 0.05
        finger = end_effectors.finger_of(h, model)
        for a, j in enumerate(act):
            f = end_effectors.FINGERS[finger[model.jnt_bodyid[j]]] if finger[model.jnt_bodyid[j]] >= 0 else ""
            name = model.joint(j).name
            if f in GRIP.tips and name != h.DEX_ABD_RIGHT.get(f) and (f != "thumb" or name != h.DEX_FLEX_RIGHT[f]):
                hold[a] += 0.1 if f == "thumb" or name == h.DEX_FLEX_RIGHT[f] else 0.15
            if f in ("index", "middle") and name == h.DEX_ABD_RIGHT.get(f):  # the way that parts the two tips
                qpos[:n] = grasp
                spread = []
                for dq in (0.0, 0.05):
                    qpos[j] = grasp[j] + dq
                    cpu.kinematics()
                    tips = end_effectors.tip_positions(h, cpu)
                    spread.append(np.linalg.norm(tips[1] - tips[2]))
                hold[a] += 0.05 if spread[1] > spread[0] else -0.05
    tool_q, dof = model.joint("tool").qposadr[0], model.joint("tool").dofadr[0]
    heavy.body_mass[tool_b], heavy.body_inertia[tool_b], heavy.opt.gravity = (
        1e4 * model.body_mass[tool_b],
        1e4 * model.body_inertia[tool_b],
        0,
    )
    heavy.body_subtreemass[tool_b] += heavy.body_mass[tool_b] - model.body_mass[tool_b]  # else float32 engines NaN
    start = {"qpos": np.r_[grasp, model.qpos0[n:]], "ctrl": hold}
    probe = build_sim(heavy, "mujoco", 1, cpu_state=True, step_refresh=False, data=start)  # each step from the pin
    for _ in range(100):
        probe.step()
        q, qd = probe.data.qpos.numpy(), probe.data.qvel.numpy()
        q[0, tool_q : tool_q + 7], qd[0, dof : dof + 6] = model.qpos0[tool_q : tool_q + 7], 0.0  # held where placed
        probe.data.qpos.assign(q)
        probe.data.qvel.assign(qd)
    return model, plan.compile(), probe.state(), hold


def _cap(sim: Sim) -> None:
    """Cap the planning solver for speed, but not on CPU MuJoCo, whose Newton then diverges on the blade."""
    if sim.physics != "mujoco":
        sim.opt.iterations, sim.opt.ls_iterations = 8, 8


def build_scene(*, plan: bool = False, hand: str = "sharpa") -> Scene:
    """The start (on the planning model if `plan`); the MJCF names `hand` by its index (`screwdriver/hand`)."""
    model, plan_model, state, _ = _build_start(hand)
    return Scene(plan_model if plan else model, setup=_cap if plan else None, data=state, nconmax=96, njmax=600)


class Costs(Component):
    """The references the caller leads and the costs on them, for the scene's hand (`screwdriver/hand`)."""

    def __init__(self, env: Env):
        hand = end_effectors.NAMES[int(env.sim.mjm.numeric("screwdriver/hand").data[0])]
        (model, _, state, hold), h = _build_start(hand), end_effectors.hand_module(hand)
        xpos = build_sim(model, "mujoco", 1, cpu_state=True, data=state).data.xpos.numpy()[0]  # the start's poses
        ref = np.zeros((1, TWIRL.steps, model.nsensordata), np.float32)
        ref[0, :, model.sensor("up").adr[0] + 2], ref[0, :, model.sensor("seat").adr[0] + 2] = 1.0, -LAYOUT.slot
        self.ctrl_ref = hold[None]
        """The action's reference `(1, nu)`: the commands that hold the grip."""
        self.sensor_ref = sensor_ref = wp.array(ref, dtype=float)
        """The screw's goal, the tool upright and seated, the tips' heights `(1, T, nsensordata)`: the caller's lead."""
        self.grip = wp.zeros((1, TWIRL.steps, 3), dtype=float)
        """Each twisting tip's grip `(1, T, 3)`: 1 while it should hold the handle, which the caller leads."""
        self.heights = np.array([xpos[model.body(h.DEX_TIPS_RIGHT[f][0]).id, 2] for f in GRIP.tips])
        """The twisting tips' heights at the start `(3,)`."""
        self.twist = np.isin(end_effectors.finger_of(h, model)[model.jnt_bodyid[model.actuator_trnid[:, 0]]], [0, 1, 2])
        """Whether each actuator's finger twists `(nu,)`."""
        geoms, finger = (
            [model.geom(g).name for g in range(model.ngeom)],
            end_effectors.finger_of(h, model)[model.geom_bodyid],
        )
        tips = [f"right_{f}_fingertip_collision" for f in GRIP.tips]
        if hand == "sharpa":  # its fitted links and knuckles, and the ring and pinky tips
            links = [g for g in geoms if g.endswith("_fit") or g.startswith(("block", "screw", "cap"))]
            links += ["right_ring_fingertip_collision", "right_pinky_fingertip_collision"]
        else:  # all but the twisting tips
            links = [g for k, g in enumerate(geoms) if finger[k] >= 0 and model.geom_contype[k] and g not in tips]
            links += [g for g in geoms if g.startswith(("block", "screw", "cap"))]
        names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
        of = {f: np.array([f"_{f}_" in n for n in names]) | (finger == i) for i, f in enumerate(end_effectors.FINGERS)}
        fingers = of["index"] | of["middle"] | of["ring"] | of["pinky"]
        zero = (np.zeros((1, model.nq)), np.zeros((1, model.nv)), np.zeros(model.nv))
        apart = {"penetration_scale": 1e8, "margin": -0.002}
        self.turn = SensorCost(sensor_ref, {"turn": 50.0})  # the screw to its goal
        # a twirling grip, tips on the handle, the tool upright, no stray touches, and slow joints
        self.speed = SensorCost(sensor_ref, {model.actuator(a).name: 0.1 for a in range(model.nu)})  # references 0
        self.height = SensorCost(sensor_ref, {f: [0, 0, 1e5] for f in GRIP.tips}, hinge=1e5 * 0.0005**2)  # 0.5 mm
        self.upright = SensorCost(sensor_ref, {"up": [8000.0] * 3, "seat": [1e7] * 3})
        self.ctrl = ControlCost(1.0, hold[None])
        self.links = ContactCost(
            links, np.zeros((1, len(links), 2)), np.zeros((1, len(links))), penalty=20.0, margin=LAYOUT.skin
        )
        self.gap = SensorCost(sensor_ref, {"gap_thumb": 1e6, "gap_index": 1e6}, hinge=1e6 * 0.003**2)  # within 3 mm
        self.gap_middle = SensorCost(sensor_ref, {"gap_middle": 1e7}, hinge=1e7 * 0.003**2)  # the middle, harder
        # a fingertip's touch costs 5, and earns 10 while `grip` is 1
        self.touch = ContactCost(tips, np.zeros((1, 3, 2)), self.grip, weight=20.0, penalty=10.0, margin=LAYOUT.skin)
        # any touch of the thumb and a finger, or of neighbouring fingers, costs
        self.thumb_apart = StateCost(*zero, penetration_groups=(of["thumb"], fingers), **apart)
        self.fingers_apart = StateCost(
            *zero, penetration_groups=(of["index"] | of["ring"], of["middle"] | of["pinky"]), **apart
        )


SUPPORT = SupportCost("handle", [f"{f}_fingertip" for f in GRIP.tips], 2, 20.0, LAYOUT.skin)
"""Two of the twisting tips stay on the handle."""
HANDS_OFF = ContactCost(["cap"], np.zeros((1, 1, 2)), np.zeros((1, 1)), penalty=200.0, margin=LAYOUT.skin)
"""Any touch of the screw's cap costs."""


SCREWDRIVER = EnvConfig(
    num_envs=1,
    dt=0.01,
    scene=build_scene,  # another hand: `Build(build_scene, hand=...)`
    devices={"hand": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="hand"),  # offsets from the commands that hold the grip
    observations={"policy": [Observation(mdp.measurement, device="hand")]},
    components={
        "costs": Costs,
        "action": Use(mdp.ReferenceTarget, ref="costs.ctrl_ref"),
        "turn": Use(mdp.CostReward, term="costs.turn", terminal=10.0),
        "speed": Use(mdp.CostReward, term="costs.speed"),
        "height": Use(mdp.CostReward, term="costs.height"),
        "upright": Use(mdp.CostReward, term="costs.upright"),
        "ctrl": Use(mdp.CostReward, term="costs.ctrl"),
        "links": Use(mdp.CostReward, term="costs.links"),
        "support": Use(mdp.CostReward, term=SUPPORT),
        "cap": Use(mdp.CostReward, term=HANDS_OFF),
        "gap": Use(mdp.CostReward, term="costs.gap"),
        "gap_middle": Use(mdp.CostReward, term="costs.gap_middle"),
        "touch": Use(mdp.CostReward, term="costs.touch"),
        "thumb_apart": Use(mdp.CostReward, term="costs.thumb_apart"),
        "fingers_apart": Use(mdp.CostReward, term="costs.fingers_apart"),
    },
    rewards={  # each term's cost; the screw's goal weighs 10 x at the horizon's end
        "turn": Reward(mdp.CostReward.cost, weight=-1.0),
        "speed": Reward(mdp.CostReward.cost, weight=-1.0),
        "height": Reward(mdp.CostReward.cost, weight=-1.0),
        "upright": Reward(mdp.CostReward.cost, weight=-1.0),
        "ctrl": Reward(mdp.CostReward.cost, weight=-1.0),
        "links": Reward(mdp.CostReward.cost, weight=-1.0),
        "support": Reward(mdp.CostReward.cost, weight=-1.0),
        "cap": Reward(mdp.CostReward.cost, weight=-1.0),
        "gap": Reward(mdp.CostReward.cost, weight=-1.0),
        "gap_middle": Reward(mdp.CostReward.cost, weight=-1.0),
        "touch": Reward(mdp.CostReward.cost, weight=-1.0),
        "thumb_apart": Reward(mdp.CostReward.cost, weight=-1.0),
        "fingers_apart": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
SCREWDRIVER_PLAN = replace(SCREWDRIVER, scene=Build(build_scene, plan=True))
"""The rollouts' task: the capsules, screwdriver, screw and block collide, with a capped solver."""
