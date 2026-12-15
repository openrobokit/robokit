"""A hand spins a cylinder about the vertical axis: `ROTATE` trains in MuJoCo Warp and, with Sharpa's, runs real."""

import functools
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp
from torch import nn

from robokit import mdp
from robokit.assets import ROBOKIT_HOME, fetch
from robokit.assets.robots import end_effectors
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import BACKENDS, Sim, SimDriver, build_sim
from robokit.sim.mjcf_scene import build_contact_sensor
from robokit.xform.numpy import pose7_to_tf_mat, tf_mat_to_pose7


SCALES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)  # the cylinder's size: radius 20 mm x scale, height 32 mm x scale


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "wuji": ((0.007118859799434971, -0.0012895088606107096, -0.001953883832061608), (0.0007868402626802104, 0.6974769993068973, 0.7165222159929103, -0.011005921536005584), (1.291, -0.5656239863853763, 0.2582699066028882, 0.10122308645825018, 1.0141693037476849, 0.0845459510096317, 0.5316529227353338, 0.27747891922964907, 0.6138280181015323, -0.010416836483695836, 0.6790427046812303, 0.431676817869995, 0.5103111315989813, 0.18190378498817622, 0.6639480408305198, 0.4434670667091325, 1.1754387877874757, 0.04288799709624043, 0.10638466473158463, 0.024081537854386954)),
    "xhand": ((0.015342067889810716, 0.009015558106677026, -0.008073742012349994), (7.737873611066502e-05, 0.7012428513969718, 0.7106324706292841, 0.057095963644512776), (1.4202380089837305, 1.0805506056456866, 0.12070333675101602, -0.1420349397731935, 1.1561558595022914, 0.6207132826961919, 0.6543739034023663, 0.9511384892689377, 0.6299886061828502, 0.9156163518448435, 1.2651602394684214, 0.274392654034005)),
    "leap": ((-0.011251620805683614, -0.0014598486500704971, -0.0041466126461647546), (0.982394915817307, 0.012850722126901491, -0.08801258579264054, -0.1642829055599416), (0.3623108617961406, -1.047, 1.2866907004499808, 0.3840541892859619, 0.7116492670378647, -0.7495137385365527, -0.1925824415520765, 1.3032353356848034, 0.7215755109267774, -0.7839006715499863, 0.4526186992025032, 0.2652083078864962, 1.1606004623363333, 0.3976264221058955, 0.9073026562725772, 0.14641967815396129)),
}  # fmt: skip
"""Sharpa's default grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@dataclass(frozen=True)
class Spec:
    """The control and physics clocks, the observation's sizes, Sharpa's default grasp and the scenes' assets."""

    dt: float = 0.05  # control period (s)
    substeps: int = 12  # physics steps of 1/240 s per control step
    episode: int = 400  # steps (20 s)
    priv: int = 9  # the privileged state
    hist: int = 30  # frames of history
    q_default: Tuple[float, ...] = tuple(np.radians([
        95.12771, -3.11244, 14.81626, -1.03493, 12.23986, 65.21091, 6.1133, 15.58495, 5.90325, 31.74149, -0.95812,
        41.88173, 12.844, 31.72383, 9.84458, 35.22366, 18.02839, 10.9712, 68.30895, 7.99151, 5.89626, 5.89875,
    ]).tolist())  # fmt: skip
    """Sharpa's 22 joints in the default grasp (rad), the reward's pose and direct control's centre."""

    def fetch(self, rel: str) -> Path:
        """The Sharpa asset `rel`, downloaded once into `~/.robokit/assets`."""
        repo = "https://raw.githubusercontent.com/Mingrui-Yu/sharpa_rl_unilab/1947dba09f13ef0c8cff07599c78e474e492089b/src/sharpa_rl_unilab/assets/"
        path = Path.home() / ".robokit" / "assets" / "sharpa_rl_unilab" / repo.split("/")[-5] / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(repo + rel, partial)
            partial.replace(path)  # a whole file or none: an interrupted download is fetched again
        return path

    @functools.lru_cache(maxsize=None)  # noqa: B019 (one frozen `SPEC`)
    def mount(self, hand: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`hand`'s root position and wxyz in Sharpa's root frame and its joints, holding Sharpa's default grasp."""
        if hand == "sharpa":
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.array(self.q_default)
        other = end_effectors.hand_module(hand)
        pos, quat, q = (np.array(x) for x in MOVED[hand])
        model = end_effectors.dex_spec(other).compile()
        for f in [
            f for f in end_effectors.fingers(other)[1:] if f in other.DEX_ABD_RIGHT
        ]:  # unspread: a wider hand's fingers would cross
            j = model.joint(other.DEX_ABD_RIGHT[f])
            q[model.jnt_qposadr[j.id]] = np.clip(0.0, *j.range)
        return pos, quat, q

    def scenes(
        self, touch_all: bool = False, scales: Tuple[float, ...] = SCALES, sides: int = 0, hand: str = "sharpa"
    ) -> List[mujoco.MjSpec]:
        """One scene per size: the hand (collision geoms, fingertip force sensors `tip_*`), the cylinder, 1/240 s."""
        self.fetch("robots/sharpa_wave/right_sharpa_wave.xml")
        scene = self.fetch("robots/sharpa_wave/scene.xml")
        specs = []
        for s in scales:
            spec = mujoco.MjSpec.from_file(str(scene))
            spec.option.timestep, spec.meshdir = self.dt / self.substeps, str(scene.parent / "meshes")
            if hand == "sharpa":
                for f, sensor in zip(end_effectors.FINGERS, spec.sensors[:5]):
                    sensor.name = f"tip_{f}"
            else:  # another hand, its MJCF's, on Sharpa's root emptied where `mount` puts it, gravity compensated
                other, (pos, quat, _) = end_effectors.hand_module(hand), self.mount(hand)
                mount = spec.body("right_hand_C_MC")
                for x in [*spec.actuators, *spec.sensors, *spec.excludes, *spec.keys, *mount.bodies, *mount.geoms]:
                    spec.delete(x)
                mount.name, child = "mount", end_effectors.dex_spec(other)
                child.option = spec.option  # the scene's
                for body in child.bodies:
                    body.gravcomp = 1.0
                root = child.body(other.DEX_ROOT_RIGHT)  # its own pose dropped: `MOVED` put it at the frame
                root.pos, root.quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
                mount.add_frame(pos=pos, quat=quat).attach_body(root, "", "")
                spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # its servos may be stiffer
                for f in end_effectors.fingers(other):  # as Sharpa's: the tip's net contact force on the cylinder
                    build_contact_sensor(spec, f"tip_{f}", (mujoco.mjtObj.mjOBJ_BODY, other.DEX_TIPS_RIGHT[f][0]),
                                         (mujoco.mjtObj.mjOBJ_GEOM, "object"), ("force",), "netforce")  # fmt: skip
            for g in [g for g in spec.geoms if not (g.contype or g.conaffinity)]:
                spec.delete(g)
            used = {g.meshname for g in spec.geoms}
            for m in [m for m in spec.meshes if m.name not in used]:
                spec.delete(m)
            for m in [m for m in spec.meshes if scene.parent in Path(m.file).parents or not Path(m.file).is_absolute()]:
                m.file = Path(m.file).name  # Sharpa's, from the hub (MuJoCo resolves it beside the XML)
                self.fetch(f"robots/sharpa_wave/meshes/{m.file}")
            spec.geom("object").size = (0.02 * s, 0.016 * s, 0)
            if sides:  # a `sides`-gon prism (32: the convex hull of a 32-segment cylinder mesh)
                a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
                ring = np.stack([0.02 * s * np.cos(a), 0.02 * s * np.sin(a), np.zeros(sides)], -1)
                vert = np.concatenate([ring + np.array([0, 0, 0.016 * s]), ring - [0, 0, 0.016 * s]])
                spec.add_mesh(name="object_prism", uservert=vert.flatten().tolist())
                g = spec.geom("object")
                g.type, g.meshname = mujoco.mjtGeom.mjGEOM_MESH, "object_prism"
            if touch_all:  # fingertip forces from every contact (as the real sensors'), not the object's
                for sensor in [s for s in spec.sensors if s.name.startswith("tip_")]:
                    sensor.reftype, sensor.refname = mujoco.mjtObj.mjOBJ_UNKNOWN, ""
            specs.append(spec)
        return specs

    def grasps(self, hand: str, scale: float, rows: int = 32, physics: Any = "mjwarp") -> np.ndarray:
        """The size's cached grasps `(rows, joints + 7)`: Sharpa's, or its first `rows` (of 32) moved, settled."""
        cache = np.load(self.fetch(f"caches/sharpa_grasp_linspace_{scale:g}.npy"))
        name = physics if isinstance(physics, str) else next(k for k, v in BACKENDS.items() if type(physics) is v)
        path = ROBOKIT_HOME / "cache" / "rotate" / name / f"{hand}_grasp_{scale:g}.npy"  # settled on `physics`
        if hand == "sharpa" or path.exists():
            return cache if hand == "sharpa" else np.load(path)
        model = self.scenes(scales=(scale,), hand=hand)[0].compile()
        root = mujoco.MjSpec.from_file(str(self.fetch("robots/sharpa_wave/scene.xml"))).body("right_hand_C_MC")
        T_world_sharpa = pose7_to_tf_mat(np.r_[root.pos, root.quat])
        pos, quat, _ = self.mount(hand)
        T_world_root = T_world_sharpa @ pose7_to_tf_mat(np.r_[pos, quat])
        qpos, ctrl = [], []
        rel = f"datasets/rotate_grasps/{hand}_grasp_linspace_{scale:g}.npy"  # each row's root pose and joints, moved
        for row, moved in zip(cache[:rows], np.load(fetch([rel]) / rel)):  # the cylinder kept on the moved hand
            pos, quat, q = moved[:3], moved[3:7], moved[7:]
            T_sharpa_obj = np.linalg.inv(T_world_sharpa) @ pose7_to_tf_mat(row[22:])
            T_root_obj = np.linalg.inv(pose7_to_tf_mat(np.r_[pos, quat])) @ T_sharpa_obj
            qpos.append(np.r_[q, tf_mat_to_pose7(T_world_root @ T_root_obj)])
            ctrl.append(q)
        probe = build_sim(model, physics, len(qpos), nconmax=32, njmax=320)  # each grasp a world; 0.5 s to settle
        probe.data.qpos.assign(np.array(qpos))
        probe.data.ctrl.assign(np.array(ctrl))
        for _ in range(round(0.5 / model.opt.timestep)):
            probe.step()
        settled, qvel, z = probe.data.qpos.numpy(), probe.data.qvel.numpy(), np.array(qpos)[:, -5]  # z: the cylinder's
        held = (abs(settled[:, -5] - z) < 0.05) & (np.linalg.norm(qvel[:, -6:-3], axis=1) < 0.05)  # not fallen, at rest
        out = settled[np.isfinite(settled).all(1) & held]
        if not len(out):
            raise RuntimeError(f"{hand} holds none of Sharpa's {scale:g} grasps")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.array(out, np.float32))
        return np.load(path)


SPEC = Spec()


def _setup(sim: Sim):
    """Check the worlds split evenly over the sizes (`rotate/scales`); each world's gravity, randomized later."""
    sizes = len(sim.mjm.numeric("rotate/scales").data)
    if sim.nworld % sizes:
        raise ValueError(f"{sim.nworld} worlds do not split evenly over {sizes} sizes")
    sim.opt.gravity = wp.array(np.tile([[0.0, 0.0, -9.81]], (sim.nworld, 1)), dtype=wp.vec3)


def build_scene(
    hand: str = "sharpa", scales: Tuple[float, ...] = SCALES, sides: int = 0, touch_all: bool = False
) -> Scene:
    """The worlds split evenly over the cylinder's `scales`; the MJCF names `hand` and them (`rotate/*`).

    Args:
        hand: The hand, one of `end_effectors.NAMES`; Sharpa's is the downloaded model.
        scales: The cylinder's sizes (1.0: radius 20 mm).
        sides: A `sides`-gon prism instead of the smooth cylinder (0).
        touch_all: Fingertip forces from every contact, not just the object's (as the real sensors).
    """
    specs = SPEC.scenes(touch_all, scales, sides, hand)
    for spec in specs:  # what the components read: the hand, its index in `end_effectors.NAMES`, and the sizes
        spec.add_numeric(name="rotate/hand", data=[end_effectors.NAMES.index(hand)])
        spec.add_numeric(name="rotate/scales", data=list(scales))
    sort_pairs = wp.get_device().is_cuda  # MuJoCo Warp's narrowphase by geom pair
    return Scene(specs, setup=_setup, torch_stream=True, nconmax=32, njmax=320, sort_pairs=sort_pairs)


def _hand(env: Env) -> str:
    """The hand the scene's MJCF names (`rotate/hand`)."""
    return end_effectors.NAMES[int(env.sim.mjm.numeric("rotate/hand").data[0])]


class Grasps(Component):
    """Each world's cylinder size and the sizes' cached grasps, as the scene's MJCF names them; the cylinder's place."""

    def __init__(self, env: Env):
        mjm, n, device = env.sim.mjm, env.num_envs, env.device
        scales = mjm.numeric("rotate/scales").data.tolist()
        self.scale_id = torch.arange(n, device=device) // (n // len(scales))
        """Each world's size, an index into the scales."""
        self.scale = torch.tensor(scales, dtype=torch.float32, device=device)[self.scale_id][:, None]
        """Each world's cylinder scale `(worlds, 1)`."""
        caches = [SPEC.grasps(_hand(env), s, physics=env.config.physics) for s in scales]
        rows = min(len(c) for c in caches)
        self.cache = torch.tensor(np.stack([c[:rows] for c in caches]), dtype=torch.float32, device=device)
        """The sizes' cached grasps `(sizes, rows, joints + 7)`: the joints, then the object's position and wxyz."""
        self.anchor = torch.tensor((-0.09559, -0.00517, 0.61906), dtype=torch.float32, device=device)
        """The object's default position."""
        self.object = int(mjm.jnt_qposadr[mjm.joint("object_joint").id])
        """The object's free joint's first qpos index."""


class Target(Component):
    """The hand's joint targets: `action / 24` rad more each step or, with `direct`, default grasp + `direct` action.

    Args:
        direct: Direct control (0.25); 0: incremental, starting at the joints a reset finds.
    """

    def __init__(self, env: Env, direct: float = 0.0):
        lo, hi = Target.ctrlrange(env)
        self.env, self.direct, self.lo, self.hi = env, direct, 0.9 * lo, 0.9 * hi
        q0 = SPEC.q_default if env.sim is None else SPEC.mount(_hand(env))[2]  # the real hand: Sharpa's
        self.q0 = torch.as_tensor(q0, dtype=torch.float32, device=env.device)
        self.target = torch.zeros(env.num_envs, len(self.q0), device=env.device)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's joint targets `target`: `Action(Target.targets, device="hand")`."""
        a = action.clamp(-1, 1)
        self.target = (self.q0 + self.direct * a if self.direct else self.target + a / 24).clamp(self.lo, self.hi)
        return self.target

    def reset(self, mask: torch.Tensor):
        start = self.q0 if self.direct else self.env.measurements["hand"]["q"]
        self.target = torch.where(mask[:, None], start, self.target)

    @staticmethod
    def driver(sim: Sim) -> SimDriver:
        """The sim hand: its joints and its fingertip force sensors (`tip_*`) as `"force"` `(worlds, fingers, 3)`."""
        names = [sim.mjm.sensor(i).name for i in range(sim.mjm.nsensor)]
        return SimDriver(sim, sensors={"force": [name for name in names if name.startswith("tip_")]})

    @staticmethod
    def ctrlrange(env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """The hand's control range, low and high `(joints,)`, from the sim or (on the real hand) Sharpa's model."""
        mjm = env.sim.mjm if env.sim is not None else SPEC.scenes(scales=(1.0,))[0].compile()
        lo, hi = torch.tensor(mjm.actuator_ctrlrange.T, dtype=torch.float32, device=env.device)
        return lo, hi


class History(Component):
    """The policy's last 30 frames: noisy joints, targets and smoothed fingertip forces, and the critic's 3 clean ones.

    Args:
        qnoise: The joints' noise, U(-qnoise, qnoise) in [-1, 1] units of their range.
        delay: The chance that a fingertip reading repeats the last one.
        gain: The fingertip forces' gain, log-uniform in [gain, 1/gain] per world.
        privileged: Also the privileged state, as a PPO teacher's (not deployable).
    """

    def __init__(
        self,
        env: Env,
        action: Target,
        qnoise: float = 0.02,
        delay: float = 0.005,
        gain: float = 1.0,
        privileged: bool = False,
    ):
        lo, hi = Target.ctrlrange(env)
        self.env, self.action, self.qnoise, self.delay, self.gain = env, action, qnoise, delay, gain
        self.privileged = privileged
        self.mid, self.range = (lo + hi) / 2, hi - lo
        n, dev = env.num_envs, env.device
        # the fingertips: the sim hand's, or the real hand's (Sharpa's 5)
        tips = 5 if env.sim is None else len(end_effectors.fingers(end_effectors.hand_module(_hand(env))))
        frame = 2 * len(lo) + tips  # the joints, their targets and the fingertip forces
        self.hist = torch.zeros(n, SPEC.hist, frame, device=dev)
        self.chist = torch.zeros(n, 3, frame + SPEC.priv, device=dev)
        self.prev_force, self.contact = torch.zeros(n, tips, device=dev), torch.zeros(n, tips, device=dev)
        self.tgain = torch.ones(n, 1, device=dev)

    def observation(self, env: Env) -> torch.Tensor:
        """The policy's frames, flattened, then (if `privileged`) the privileged state."""
        h = self.hist.flatten(1)
        return torch.cat([h, self.privileged_state(env)], -1) if self.privileged else h

    def clean(self, env: Env) -> torch.Tensor:
        """The critic's last 3 clean frames, flattened."""
        return self.chist.flatten(1)

    def step(self, env: Env):
        everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.observe(everyone, ~everyone)

    def reset(self, mask: torch.Tensor):
        g = math.log(self.gain)
        tgain = torch.exp(g + (-g - g) * torch.rand(self.env.num_envs, 1, device=self.env.device))
        self.tgain = torch.where(mask[:, None], tgain, self.tgain)
        self.observe(mask, mask)

    def observe(self, update: torch.Tensor, fresh: torch.Tensor):
        """Read the `update` worlds' joints and forces into their frames; the `fresh` ones get zero forces, all 30."""
        env, u, z = self.env, update[:, None], fresh[:, None]
        q, force = env.measurements["hand"]["q"], env.measurements["hand"]["force"]
        target = self.action.target
        raw = torch.where(z, 0.0, (force.norm(dim=-1) * self.tgain).clamp(0.0, 4.0))
        smooth = 0.5 * raw + 0.5 * torch.where(z, 0.0, self.prev_force)
        self.prev_force = torch.where(u, raw, self.prev_force)
        qn = 2 * (q - self.mid) / self.range
        delayed = (torch.rand_like(smooth) < self.delay) & ~z  # the last reading again
        self.contact = torch.where(u, torch.where(delayed, self.contact, smooth), self.contact)
        noisy = qn + torch.empty_like(qn).uniform_(-self.qnoise, self.qnoise)
        frame = torch.cat([noisy, target, self.contact], -1).clamp(-5, 5)[:, None]
        u3, z3 = u[:, :, None], z[:, :, None]
        self.hist = torch.where(u3, torch.where(z3, frame, torch.cat([self.hist[:, 1:], frame], 1)), self.hist)
        if env.sim is not None:  # the critic's clean frames
            clean = torch.cat([qn, target, raw, self.privileged_state(env)], -1).clamp(-5, 5)[:, None]
            self.chist = torch.where(u3, torch.where(z3, clean, torch.cat([self.chist[:, 1:], clean], 1)), self.chist)

    @staticmethod
    def privileged_state(env: Env) -> torch.Tensor:
        """The object's position from its default, the friction scale, its mass and com, the cylinder's size."""
        physics, grasps = env.component(Randomize), env.component(Grasps)
        o = grasps.object
        p = env.sim.data.torch.qpos[:, o : o + 3] - grasps.anchor
        return torch.cat([p, physics.fric_scale, physics.mass_now, physics.com, grasps.scale], -1)


class Randomize(Component):
    """A reset at a cached grasp, its physics (gains, friction, the object's mass and com, gravity) random; pushes.

    Args:
        qnoise: The grasp's joints + U(-`qnoise`, `qnoise`) rad.
        pushes: Push the object: each step a new N(0, (2 m)^2) N force with chance 1/4, else the last, decaying.
        friction: The friction scale's range.
        spin: Torsional and rolling friction x U(spin, 1).
        joint: The joints' dry friction x U(joint, 1).
        mass: The object's mass range (kg).
    """

    def __init__(
        self,
        env: Env,
        grasps: Grasps,
        friction: Tuple[float, float] = (0.75, 1.25),
        spin: float = 1.0,
        joint: float = 1.0,
        mass: Tuple[float, float] = (0.01, 0.25),
        qnoise: float = 0.0,
        pushes: bool = True,
    ):
        self.friction, self.spin, self.joint, self.mass_range, self.qnoise = friction, spin, joint, mass, qnoise
        self.grasps, self.pushes = grasps, pushes
        mjm, m, n, device = env.sim.mjm, env.sim.model, env.num_envs, env.device
        self.kp0 = torch.tensor(mjm.actuator_gainprm[:, 0], dtype=torch.float32, device=device)
        self.kd0 = torch.tensor(-mjm.actuator_biasprm[:, 2], dtype=torch.float32, device=device)
        self.obj = mjm.body("object").id
        hand = [i for i in range(mjm.ngeom) if mjm.geom_bodyid[i] not in (0, self.obj)]
        elastomer = [i for i in hand if mjm.geom(i).name.endswith("_elastomer")]
        metal = [i for i in hand if i not in elastomer]
        self.fric_ids = [mjm.geom("object").id, *elastomer, *metal]
        base = np.array([[2.0, 0.1, 0.02]] * (1 + len(elastomer)) + [list(mjm.geom_friction[metal[0]])] * len(metal))
        self.fric0 = torch.tensor(base / base[:, :1], dtype=torch.float32, device=device)  # per unit sliding friction
        self.nfric = (1, len(elastomer), len(metal))
        self.ipos0 = torch.tensor(mjm.body_ipos[self.obj], dtype=torch.float32, device=device)
        self.gain, self.bias = wp.to_torch(m.actuator_gainprm), wp.to_torch(m.actuator_biasprm)
        self.fric, self.mass = wp.to_torch(m.geom_friction), wp.to_torch(m.body_mass)
        self.frictionloss = wp.to_torch(m.dof_frictionloss)
        self.frictionloss0 = self.frictionloss.clone()
        self.ipos = wp.to_torch(m.body_ipos)
        # the object's constants derived from its mass and center of mass (mj_setConst's), kept by hand at each reset
        self.subtree, self.binv = wp.to_torch(m.body_subtreemass), wp.to_torch(m.body_invweight0)
        self.dinv, self.dofs = wp.to_torch(m.dof_invweight0), int(mjm.jnt_dofadr[mjm.body_jntadr[self.obj]])
        self.inv_inertia = 1 / wp.to_torch(m.body_inertia)[:, self.obj].clone()  # each world's size
        self.gravity = wp.to_torch(env.sim.opt.gravity)
        self.kp, self.kd = torch.zeros(n, mjm.nu, device=device), torch.zeros(n, mjm.nu, device=device)
        self.fric_scale, self.mass_now = torch.zeros(n, 1, device=device), torch.zeros(n, 1, device=device)
        self.com, self.force = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
        self.env, self.xfrc = env, env.sim.data.torch.xfrc_applied

    def sample(self, env: Env, mask: torch.Tensor):
        """Start the worlds `mask` marks at a cached grasp with new physics: `Reset(Randomize.sample)`."""
        n, dev, m, d = env.num_envs, env.device, mask[:, None], env.sim.data.torch
        # the grasp: a random cached one of the world's size, the joints moved, at rest
        env.sim.reset(wp.from_torch(mask.int()))
        cache = self.grasps.cache
        row = cache[self.grasps.scale_id, torch.randint(cache.shape[1], (n,), device=dev)]
        j = cache.shape[-1] - 7  # the hand's joints, then the object's pose
        q = row[:, :j] + self.qnoise * (2 * torch.rand(n, j, device=dev) - 1)
        d.qpos[:] = torch.where(m, torch.cat([q, row[:, j:]], -1), d.qpos)
        d.qvel[:] = torch.where(m, 0.0, d.qvel)
        u = self.uniform  # the gains x U(0.5, 1) or U(1, 2), evenly
        kp, kd = [
            k * torch.where(torch.rand(n, j, device=dev) > 0.5, u(0.5, 1.0, j), u(1.0, 2.0, j))
            for k in (self.kp0, self.kd0)
        ]
        self.kp, self.kd = torch.where(m, kp, self.kp), torch.where(m, kd, self.kd)
        self.gain[:, :, 0], self.bias[:, :, 1], self.bias[:, :, 2] = self.kp, -self.kp, -self.kd
        # the asset's friction times one scale, with torsional and rolling friction also scaled by U(spin, 1)
        scale, free = u(*self.friction, 1), u(self.spin, 1.0, 1)
        base = self.fric0 * torch.tensor([2.0] * sum(self.nfric[:2]) + [1.0] * self.nfric[2], device=dev)[:, None]
        new = base * scale[:, :, None] * torch.stack([torch.ones_like(free), free, free], -1)
        self.fric[:, self.fric_ids] = torch.where(m[:, :, None], new, self.fric[:, self.fric_ids])
        self.fric_scale = torch.where(m, scale, self.fric_scale)
        self.mass_now = torch.where(m, u(*self.mass_range, 1), self.mass_now)
        self.com = torch.where(m, u(-0.01, 0.01, 3), self.com)
        self.mass[:, self.obj], self.ipos[:, self.obj] = self.mass_now[:, 0], self.ipos0 + self.com
        self.frictionloss[:] = torch.where(m, self.frictionloss0 * u(self.joint, 1.0, 1), self.frictionloss)
        g = nn.functional.normalize(torch.randn(n, 3, device=dev), dim=-1) * 9.81  # gravity from any direction
        self.gravity[:] = torch.where(m, g, self.gravity)
        self.subtree[:, self.obj], self.binv[:, self.obj, 0] = self.mass_now[:, 0], 1 / self.mass_now[:, 0]
        inv = self.inv_inertia  # translation's: 1/m + (r x e_i)^T I^-1 (r x e_i), averaged over i (as mj_setConst)
        trans = 1 / self.mass_now + (self.com.square() * (inv.sum(-1, keepdim=True) - inv)).sum(-1, keepdim=True) / 3
        self.dinv[:, self.dofs : self.dofs + 3] = trans.expand(-1, 3)

    def uniform(self, lo: float, hi: float, *shape: int) -> torch.Tensor:
        """Each world's U(`lo`, `hi`) draws `(worlds, *shape)`."""
        return lo + (hi - lo) * torch.rand(self.env.num_envs, *shape, device=self.env.device)

    def step(self, env: Env):
        if not self.pushes:
            return
        trig = torch.rand(env.num_envs, 1, device=env.device) < 0.25
        push = torch.randn(env.num_envs, 3, device=env.device) * self.mass[:, self.obj, None] * 2.0
        self.force = torch.where(trig, push, self.force * 0.9 ** (env.dt / 0.08))
        self.xfrc[:, self.obj, :3] = self.force

    def reset(self, mask: torch.Tensor):
        self.force = torch.where(mask[:, None], 0.0, self.force)
        self.xfrc[:, self.obj, :3] = self.force


class Rotation(Component):
    """The object's spin about the vertical (rad/s, within +-0.5), the finite-difference motion, the step's `rewards`.

    Args:
        threshold: The fingertip force above which `rewards["force"]` counts (N).

    Attributes:
        rewards: The step's penalties and metrics, by name.
        dropped: The object left its height band, 2 cm about where a reset put it, or the state went non-finite.
    """

    def __init__(self, env: Env, action: Target, grasps: Grasps, threshold: float = 0.0):
        self.env, self.action, n, self.threshold = env, action, env.num_envs, threshold
        self.q0, self.o, self.anchor, dev = action.q0, grasps.object, grasps.anchor, env.device
        m, j = env.sim.mjm, env.sim.mjm.actuator_trnid[:, 0]  # each servo's force limit, its own or its joint's
        limit = np.minimum(np.where(m.actuator_forcelimited, m.actuator_forcerange[:, 1], np.inf),
                           np.where(m.jnt_actfrclimited[j], m.jnt_actfrcrange[j, 1], np.inf))  # fmt: skip
        self.limit = torch.tensor(limit, dtype=torch.float32, device=dev)  # Sharpa's: none
        self.prev_q, self.qd, self.tau = (torch.zeros(n, len(self.q0), device=dev) for _ in range(3))
        self.prev_p, self.linvel, self.angvel = (torch.zeros(n, 3, device=dev) for _ in range(3))
        self.prev_q_wxyz, self.band = torch.zeros(n, 4, device=dev), torch.zeros(n, 2, device=dev)
        self.dropped, self.rewards = torch.zeros(n, dtype=torch.bool, device=dev), {}

    def spin(self, env: Env) -> torch.Tensor:
        """The object's spin about the vertical, within +-0.5 rad/s: `Reward(Rotation.spin, ...)`."""
        return self.angvel[:, 2].clamp(-0.5, 0.5)

    def reward(self, env: Env, name: Literal["speed", "torque", "work", "pose", "centered", "force"]) -> torch.Tensor:
        """The step's penalty or metric `name`: `Reward(Rotation.reward, weight=..., name=...)`."""
        return self.rewards[name]

    def ended(self, env: Env) -> torch.Tensor:
        """`dropped`: the object left its height band or the state went non-finite."""
        return self.dropped

    def step(self, env: Env):
        everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.estimate(everyone, ~everyone)
        qpos, measured = env.sim.data.torch.qpos, env.measurements["hand"]
        self.rewards = {
            "speed": self.linvel.abs().sum(-1),  # the object's, summed over the axes (m/s)
            "torque": self.tau.square().sum(-1),
            "work": (self.tau * self.qd).sum(-1).square(),  # the squared mechanical power
            "pose": (measured["q"] - self.q0).square().sum(-1),  # the joints' squared distance from the default grasp
            # 1 / (the object's distance from its default position + 1 mm)
            "centered": 1 / ((qpos[:, self.o : self.o + 3] - self.anchor).norm(dim=-1) + 0.001),
            # each fingertip's true contact force above `threshold`, summed
            "force": (measured["force"].norm(dim=-1) - self.threshold).clamp(min=0).sum(-1),
        }
        z = qpos[:, self.o + 2]
        self.dropped = (z < self.band[:, 0]) | (z > self.band[:, 1]) | ~torch.isfinite(qpos).all(-1)

    def reset(self, mask: torch.Tensor):
        self.estimate(mask, mask)
        z = self.env.sim.data.torch.qpos[:, self.o + 2 : self.o + 3]
        band = z + torch.tensor([-0.02, 0.02], device=self.env.device)
        self.band = torch.where(mask[:, None], band, self.band)

    def estimate(self, update: torch.Tensor, fresh: torch.Tensor):
        """The `update` worlds' joint and object velocities since the last step (zero when `fresh`), and torques."""
        env, u, z = self.env, update[:, None], fresh[:, None]
        q, pose = env.measurements["hand"]["q"], env.sim.data.torch.qpos[:, self.o : self.o + 7]
        p, q_wxyz = pose[:, :3], pose[:, 3:]
        self.qd = torch.where(u, torch.where(z, 0.0, (q - self.prev_q) / env.dt), self.qd)
        self.linvel = torch.where(u, torch.where(z, 0.0, (p - self.prev_p) / env.dt), self.linvel)
        angvel = torch.where(z, 0.0, self.quat_angvel(q_wxyz, self.prev_q_wxyz) / env.dt)
        self.angvel = torch.where(u, angvel, self.angvel)
        gain, bias = wp.to_torch(env.sim.model.actuator_gainprm), wp.to_torch(env.sim.model.actuator_biasprm)
        self.tau = (gain[:, :, 0] * (self.action.target - q) + bias[:, :, 2] * self.qd).clamp(-self.limit, self.limit)
        self.prev_q, self.prev_p = torch.where(u, q, self.prev_q), torch.where(u, p, self.prev_p)
        self.prev_q_wxyz = torch.where(u, q_wxyz, self.prev_q_wxyz)

    @staticmethod
    def quat_angvel(q_wxyz: torch.Tensor, q_wxyz_prev: torch.Tensor) -> torch.Tensor:
        """The world-frame rotation vector taking unit quaternions `q_wxyz_prev` to `q_wxyz`, q q_prev^-1."""
        w0, v0 = q_wxyz_prev[:, :1], -q_wxyz_prev[:, 1:]
        w = q_wxyz[:, :1] * w0 - (q_wxyz[:, 1:] * v0).sum(-1, keepdim=True)
        v = q_wxyz[:, :1] * v0 + w0 * q_wxyz[:, 1:] + torch.linalg.cross(q_wxyz[:, 1:], v0, dim=-1)
        v = v * torch.sign(w + 1e-12)
        s = v.norm(dim=-1, keepdim=True)
        return v * 2 * torch.atan2(s, w.abs()) / s.clamp(min=1e-9)


ROTATE = EnvConfig(
    num_envs=8,  # a multiple of the sizes' count
    dt=SPEC.dt,
    scene=build_scene,
    devices={"hand": Target.driver},
    actions=Action(Target.targets, device="hand"),
    observations={
        "policy": [Observation(History.observation, pure=True)],
        "critic": [Observation(History.clean, pure=True)],
    },
    components={
        "grasps": Grasps,
        "action": Target,
        "policy/0": History,
        "rotation": Rotation,
        "randomize": Randomize,
    },
    rewards={
        "rotation": Reward(Rotation.spin, weight=2.5),
        "linear_velocity": Reward(Rotation.reward, weight=-0.3, name="speed"),
        "pose": Reward(Rotation.reward, weight=-0.4, name="pose"),
        "torque": Reward(Rotation.reward, weight=-0.1, name="torque"),
        "work": Reward(Rotation.reward, weight=-0.5, name="work"),
        "centered": Reward(Rotation.reward, weight=0.003, name="centered"),
        "force": Reward(Rotation.reward, weight=0.0, name="force"),  # a penalty's weight, -0.1 per N
    },
    terminations={
        "dropped": Termination(Rotation.ended),
        "timeout": Termination(mdp.time_out, time_out=True, steps=SPEC.episode),
    },
    resets={"randomize": Reset(Randomize.sample)},
)
"""The eval's task: the sizes' smooth cylinders, eval randomization, 20 s episodes; Sharpa's hand, another by
`replace(ROTATE, scene=Build(build_scene, hand=name))`."""


__all__ = [
    "ROTATE",
    "SCALES",
    "SPEC",
    "Grasps",
    "History",
    "Randomize",
    "Rotation",
    "Target",
    "build_scene",
]
