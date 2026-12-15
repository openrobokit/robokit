"""A hand turns a cube to goal after goal (Dex-SuperMimic's hand1-reorient) in MuJoCo Warp: `SUPERMIMIC_REORIENT`."""

import functools
import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp
from torch import nn

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver


WUJI = "https://raw.githubusercontent.com/wuji-technology/wuji-description/829c9aa27cb12c3a49d5b8d63c9869dd8f656702/"


@dataclass(frozen=True)
class Spec:
    """The scene (Wuji Hand 1's MJCF and default pose, the mount, the wrist tag, the cube) and the task's constants."""

    hand_xml: str = "hand/body-with-soft/mjcf/right_simplified.xml"
    root_quat: Tuple[float, float, float, float] = (0.70710678, 0.0, -0.70710678, 0.0)
    """The mount (the palm frame): R_y(-90 deg), Wuji Hand 1's palm normal (its x) up; other hands' palms match it."""
    tag_pos: Tuple[float, float, float] = (0.0262, 0.0, -0.0563)
    """The wrist tag's position in the mount's frame."""
    tag_quat: Tuple[float, float, float, float] = (0.70710678, 0.0, 0.70710678, 0.0)
    """The wrist tag's orientation in the mount's frame."""
    cube_pos: Tuple[float, float, float] = (-0.0967, 0.0100, 0.5599)
    cube_half: float = 0.027
    cube_mass: float = 0.120
    q_default: List[float] = field(default_factory=lambda: [0.8, -0.0215, 0.285, 0.582, 0.441, 0.163, 0.822, 0.494,
        0.448, -0.0832, 0.883, 0.305, 0.594, -0.268, 1.13, 0.18, 1.2, -0.228, 0.794, 0.407])  # fmt: skip
    palm_excludes: Tuple[str, ...] = (
        "finger1_link1", "finger1_link2", "finger2_link2", "finger3_link2", "finger4_link2", "finger5_link2"
    )  # fmt: skip

    dt: float = 0.02
    """Control period (s)."""
    warmup: int = 20
    """Steps at the default pose."""
    alpha: float = 0.3
    """EMA of the position targets."""
    scale: float = 0.5
    """Action scale (rad)."""
    hold: int = 13
    """Steps within `threshold` for a goal."""
    window: int = 50
    """Steps after a goal until the next."""
    threshold: float = 0.2
    """Goal orientation threshold (rad)."""
    max_outside: int = 25
    """The cage counter's drop threshold."""
    max_count: float = 37.5
    """The cage counter's cap."""


SPEC = Spec()


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "sharpa": ((-0.015371384105319422, -0.0019029691391536027, -0.01626071510153572), (0.999966997621234, 0.00044810616451243084, 0.00806082325444558, 0.000908844156696831), (0.8771807987515543, 0.11424195159501283, 0.2701919685037524, -0.2989449351582678, 0.11776321521621824, 0.4499442291594363, -0.03685398019386277, 0.5326877809562085, 0.3869997372228795, 0.31660913654210676, 0.07957299268403517, 0.6711418637217719, 0.5209235126816836, 0.5175239347925299, 0.2305681478281656, 0.6917533133103007, 0.727676214333087, 0.0, 1.0739850965549862, -0.06160005704418836, 0.7602412184602372, 0.2733835497994903)),
    "wuji": ((-0.011159453313725953, 0.0009155179646744189, -0.014796939802978509), (-0.008986460151956999, 0.7097308617249757, 0.7044152270872632, -0.0007316397064930187), (0.8879401737179694, -0.4021689809066129, 0.11981262132913884, 0.05159350997643925, 0.46790835882147613, -0.027994108163420732, 0.6655761229843868, 0.4500606601507897, 0.4419666544693992, 0.06837787416808988, 0.7423209888371225, 0.5047109796803655, 0.5779277887266332, 0.23351798382352426, 0.8297278082974664, 0.5372094891794901, 1.2192760390602904, 0.18220821909571355, 0.5296248398833527, 0.2605535072349218)),
    "xhand": ((-0.005012996601515717, 0.00969610798899708, -0.023132725515499535), (-0.0028209973327620558, 0.7219873623838784, 0.6887709048190234, 0.06573379044907357), (0.800662856065756, 1.0115041685668604, 0.14734689043936677, 0.175, 0.6651120782038676, 0.7183525594941402, 0.564183385358211, 0.8289089801204235, 0.7877861718683782, 1.0183096607719375, 1.5812436758024286, 0.34636541971122076)),
    "leap": ((-0.03224371972610891, 0.0007920665804640459, -0.006431657906572505), (0.997470441955088, 0.03346580000983033, -0.030674517950041568, -0.054697638012586106), (-0.05766861094761422, -0.7795523085980136, 1.196769098966044, 0.7700021306219611, 0.08272673639298989, -0.7119750234762767, 0.6534906075737545, 1.206089305813932, 0.4098395281473386, -1.02006506844641, 0.5788738581661914, 1.1006988955844577, 0.7857958617124119, 0.4509541355760863, 0.892922394862282, 0.3063097137699735)),
}  # fmt: skip
"""Wuji Hand 1's default grasp on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _home(hand: str) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """The hand's default joints and its root's 7D pose on the mount: Wuji Hand 1's, else `MOVED`'s."""
    if hand == "wuji1":
        return tuple(SPEC.q_default), (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    pos, quat, q = (np.array(x) for x in MOVED[hand])
    return tuple(q.tolist()), tuple(np.r_[pos, quat].tolist())


class Task:
    """The task logic on palm-frame states and the memory: targets, observations, goal logic and imagined rewards.

    Args:
        mjm: The scene, the hand's `nj` joints and actuators first; its bodies `hand/*`, under the `mount`.
        device: Torch device.
        q0: The hand's default joints.
        abd: Each joint an abduction joint, which the reset leaves as it is.
    """

    def __init__(self, mjm: mujoco.MjModel, device: torch.device, q0: Tuple[float, ...], abd: List[bool]):
        kw = {"dtype": torch.float32, "device": device}
        self.nj = nj = mjm.nu
        lo, hi = torch.tensor(mjm.jnt_range[:nj].T, **kw)
        self.mid, self.half = (lo + hi) / 2, 0.9 * (hi - lo) / 2  # the soft limits: 90% of the range
        self.lo, self.hi, self.q0 = self.mid - self.half, self.mid + self.half, torch.tensor(q0, **kw)
        self.open = ~torch.tensor(abd, device=device)
        self.kp, self.kv = (
            torch.tensor(mjm.actuator_gainprm[:, 0], **kw),
            torch.tensor(-mjm.actuator_biasprm[:, 2], **kw),
        )
        joint_frc = mjm.jnt_actfrcrange[mjm.actuator_trnid[:, 0], 1]  # where the servo has no force range
        self.fmax = torch.tensor(np.where(mjm.actuator_forcelimited, mjm.actuator_forcerange[:, 1], joint_frc), **kw)
        self.tag_pos, self.tag_rot = (
            torch.tensor(SPEC.tag_pos, **kw),
            Task.quat_matrix(torch.tensor(SPEC.tag_quat, **kw)),
        )
        assert not mjm.jnt_pos[:nj].any(), "hinges through their bodies' origins"
        # the hand's bodies level by level below the mount: parents in the level above (None: one or in order)
        bodies = [b for b in range(mjm.nbody) if mjm.body(b).name.startswith("hand/")]
        self.levels, order, level = [], [], [int(mjm.body_parentid[bodies[0]])]
        while level:
            below = [b for b in bodies if mjm.body_parentid[b] in level]
            if below:
                parents = [level.index(mjm.body_parentid[b]) for b in below]
                in_order = len(level) == 1 or parents == list(range(len(below)))
                self.levels.append((None if in_order else torch.tensor(parents, device=device), len(below)))
                order += below
            level = below
        jnt = np.where(mjm.body_jntnum[order] > 0, mjm.body_jntadr[order], -1)  # -1: no joint
        axis = mjm.jnt_axis[np.maximum(jnt, 0)]
        (x, y, z), o = axis.T, np.zeros(len(order))
        skew = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 3, 3)  # [axis]x
        outer, eye, has = np.einsum("ji,jk->jik", axis, axis), np.eye(3), (jnt >= 0)[:, None, None]
        rot = Task.quat_matrix(torch.tensor(mjm.body_quat[order], **kw))
        # each body in its parent: T_parent_body[0] + cos(angle) [1] + sin(angle) [2] (Rodrigues)
        self.order = torch.tensor(np.maximum(jnt, 0), device=device)
        self.T_parent_body = torch.zeros(3, len(order), 4, 4, device=device)
        self.T_parent_body[0, :, :3, :3] = rot @ torch.tensor(np.where(has, outer, eye), **kw)
        self.T_parent_body[1, :, :3, :3] = rot @ torch.tensor((eye - outer) * has, **kw)
        self.T_parent_body[2, :, :3, :3] = rot @ torch.tensor(skew * has, **kw)
        self.T_parent_body[0, :, :3, 3], self.T_parent_body[0, :, 3, 3] = torch.tensor(mjm.body_pos[order], **kw), 1
        self.margin = torch.tensor([0.03, 0.01, 0.01], **kw)  # the cage above the palm (its normal, x) and around
        self.memory = {
            "c1": nj,  # EMA targets of this step
            "c2": nj,  # EMA targets of the last step
            "a1": nj,  # raw actions of this step
            "a2": nj,  # raw actions of the last step
            "goal": 9,  # the goal in the palm frame
            "hold": 1,  # hold steps
            "window": 1,  # success window flag
            "timer": 1,  # success window steps
            "rhold": 1,  # within-threshold steps in the running window
            "rsnap": 1,  # within-threshold steps in the last window
            "within": 1,  # within the threshold
            "cage": 1,  # cage counter
            "age": 1,  # episode steps
        }
        self.frame = (nj, nj, 3, 6, nj)
        """An observation frame's values: joints, their target error, cube position, orientation error, action."""

    def ema(self, a: torch.Tensor, m: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The PD targets: default + 0.5 a within the soft limits, EMA-smoothed, the default during warm-up."""
        raw = (self.q0 + SPEC.scale * a.clamp(-1, 1)).clamp(self.lo, self.hi)
        return torch.where(m["age"] < SPEC.warmup, self.q0, SPEC.alpha * raw + (1 - SPEC.alpha) * m["c1"])

    def observation(self, x: torch.Tensor, m: Dict[str, torch.Tensor]) -> torch.Tensor:
        """(B, 3 nj + 9): normalized joints and target errors, the cube's pose error to the goal, the last action."""
        q, p, r = x[:, : self.nj], x[:, -18:-15], x[:, -15:-6].view(-1, 3, 3)
        q, c = (((v - self.mid) / (self.half + 1e-6)).clamp(-1, 1) for v in (q, m["c1"]))  # normalized
        err = self.tag_rot.T @ r @ m["goal"].view(-1, 3, 3).transpose(1, 2) @ self.tag_rot
        return torch.cat([q, q - c, (p - self.tag_pos) @ self.tag_rot, err[:, 1:].flatten(1), m["a2"]], -1)

    def command(self, x: torch.Tensor, m: Dict[str, torch.Tensor], goal: torch.Tensor, soft: bool) -> tuple:
        """Advance the goal logic on state `x`; a switch draws `goal`. Returns (memory, goals reached)."""
        err = Task.so3_log(x[:, -15:-6].view(-1, 3, 3) @ m["goal"].view(-1, 3, 3).transpose(1, 2)).norm(
            dim=-1, keepdim=True
        )
        within, window = Task.gate(SPEC.threshold - err, 0.02, soft), m["window"]
        hold = (1 - window) * within * (m["hold"] + 1) + window * m["hold"]
        reached = (1 - window) * Task.gate(hold - SPEC.hold + 0.5, 0.25, soft)
        window = window + (1 - window) * reached
        timer = (1 - reached) * m["timer"] + window
        count = (1 - reached) * (m["rhold"] + window * within)
        keep = 1 - window * Task.gate(timer - SPEC.window + 0.5, 0.25, soft)  # 0: the window is over, the next goal
        out = dict(m, goal=torch.where(keep < 0.5, goal.flatten(1), m["goal"]), hold=keep * (1 - reached) * hold,
                   window=keep * window, timer=keep * timer, rhold=keep * count, rsnap=count, within=within)  # fmt: skip
        return out, reached[:, 0]

    def links(self, q: torch.Tensor) -> torch.Tensor:
        """(B, bodies, 3): the hand's body origins in the palm frame, by forward kinematics, a tree level at a time."""
        angle = q[:, self.order][..., None, None]  # each body's hinge, in level order
        T0, T1, T2 = self.T_parent_body
        T_parent_body = torch.addcmul(torch.addcmul(T0, torch.cos(angle), T1), torch.sin(angle), T2)
        out, k = [], 0  # each level's T_palm_body
        for parents, n in self.levels:
            T = T_parent_body[:, k : k + n]
            out.append((out[-1] if parents is None else out[-1][:, parents]) @ T if out else T)
            k += n
        return torch.cat(out, 1)[..., :3, 3]

    def reward(self, x: torch.Tensor, x1: torch.Tensor, m: Dict[str, torch.Tensor], c: torch.Tensor) -> tuple:
        """Their reward of the step x -> x1 (soft cage, analytic PD torques), times dt, and the next cage counter."""
        q1, p1 = x1[:, : self.nj], x1[:, -18:-15]
        theta = Task.so3_log(x1[:, -15:-6].view(-1, 3, 3) @ m["goal"].view(-1, 3, 3).transpose(1, 2)).norm(dim=-1)
        pts = self.links(q1)
        lo, hi = pts.amin(1) - 0.01, pts.amax(1) + self.margin
        outside = torch.sigmoid(torch.maximum(lo - p1, p1 - hi).amax(-1, keepdim=True) / 0.002)
        cage = (outside * (m["cage"] + 1) + (1 - outside) * (m["cage"] - 0.5).clamp(min=0)).clamp(max=SPEC.max_count)
        tau = (self.kp * (c - x[:, : self.nj]) - self.kv * x[:, self.nj : 2 * self.nj]).clamp(
            -self.fmax, self.fmax
        ) / self.fmax
        r = (15 * (1 - (theta - SPEC.threshold).clamp(min=0) / math.pi).clamp(min=0) - 0.2 * (q1 - self.q0).square().sum(-1)
             - 30 * (c - 2 * m["c1"] + m["c2"]).square().sum(-1) * (m["age"][:, 0] >= 2) - 24 * tau.square().sum(-1)
             - 500 * (outside * 4 * cage / SPEC.max_outside)[:, 0] + 4.694 * (m["window"] * m["within"] * m["rsnap"])[:, 0])  # fmt: skip
        return r * SPEC.dt, cage

    @staticmethod
    def gate(v: torch.Tensor, width: float, soft: bool) -> torch.Tensor:
        """1 where `v` > 0, else 0: smoothed over `width` by a sigmoid if `soft`."""
        return torch.sigmoid(v / width) if soft else (v > 0).float()

    @staticmethod
    def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        aw, ax, ay, az = a.unbind(-1)
        bw, bx, by, bz = b.unbind(-1)
        return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)  # fmt: skip

    @staticmethod
    def quat_conj(q: torch.Tensor) -> torch.Tensor:
        return torch.cat([q[..., :1], -q[..., 1:]], -1)

    @staticmethod
    def rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Rotate `v` (..., 3) by unit quaternions `q` (..., 4)."""
        w, (u, v) = q[..., :1], torch.broadcast_tensors(q[..., 1:], v)
        t = 2.0 * torch.linalg.cross(u, v, dim=-1)
        return v + w * t + torch.linalg.cross(u, t, dim=-1)

    @staticmethod
    def quat_matrix(q: torch.Tensor) -> torch.Tensor:
        """(..., 3, 3): the rotation matrices of `q`."""
        w, x, y, z = q.unbind(-1)
        return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))  # fmt: skip

    @staticmethod
    def random_rotation(n: int, device: Union[str, torch.device]) -> torch.Tensor:
        """(n, 3, 3), uniform on SO(3)."""
        return Task.quat_matrix(nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1))

    @staticmethod
    def so3_log(r: torch.Tensor) -> torch.Tensor:
        """The rotation vectors of `r` (..., 3, 3)."""
        vee = 0.5 * torch.stack(
            [r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1
        )
        s, c = (
            vee.norm(dim=-1, keepdim=True),
            ((r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2).clamp(-1, 1),
        )
        return vee * torch.atan2(s, c) / s.clamp(min=1e-7)

    def flat_history(self, h: torch.Tensor) -> torch.Tensor:
        """(B, 3, frame) frames, oldest first -> (B, 3 frame): each value's 3 frames, value after value."""
        return torch.cat([t.flatten(1) for t in h.split(self.frame, -1)], -1)


def _fetch(rel: str) -> Path:
    """The Wuji Hand 1 repository's file `rel`, downloaded once under `~/.robokit/assets/wuji-description`."""
    path = Path.home() / ".robokit" / "assets" / "wuji-description" / WUJI.split("/")[-2] / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WUJI + rel, path)
    return path


def build_scene(hand: str = "wuji1") -> Scene:
    """The hand (`end_effectors.NAMES`, "wuji1") mocap-mounted, a cube, a floor; its text `supermimic_reorient/hand`."""
    scene = mujoco.MjSpec()
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 0.01, 10, 20
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if hand == "wuji1":  # GitHub's model, collision geoms only, with the task's contact values
        xml = mujoco.MjSpec.from_string(_fetch(SPEC.hand_xml).read_text())
        for g in [g for g in xml.geoms if not (g.contype or g.conaffinity)]:
            xml.delete(g)
        used = {g.meshname for g in xml.geoms}
        for m in [m for m in xml.meshes if m.name not in used]:
            xml.delete(m)
        scene.assets = {m.file: _fetch(str(Path(SPEC.hand_xml).parent.parent / m.file.removeprefix("../"))).read_bytes()
                        for m in xml.meshes}  # fmt: skip
        for g in xml.geoms:
            g.friction, g.solref, g.priority = (0.7, 0.005, 0.0001), (0.02, 1.5), 1
        for link in SPEC.palm_excludes:
            xml.add_exclude(bodyname1="right_palm_link", bodyname2=f"right_{link}")
    else:  # its own MJCF and contact values
        xml = end_effectors.dex_spec(end_effectors.hand_module(hand))
    root = xml.body("right_palm_link" if hand == "wuji1" else end_effectors.hand_module(hand).DEX_ROOT_RIGHT)
    T_mount_root = _home(hand)[1]
    root.pos, root.quat = T_mount_root[:3], T_mount_root[3:]
    xml.option = scene.option
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    mount = scene.worldbody.add_body(name="mount", pos=(0, 0, 0.5), quat=SPEC.root_quat, mocap=True)
    mount.add_frame().attach_body(root, "hand/", "")
    cube = scene.worldbody.add_body(name="cube", pos=SPEC.cube_pos)
    cube.add_freejoint()
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(SPEC.cube_half,) * 3, mass=SPEC.cube_mass, friction=(0.3, 0.005, 0.0001),
                  solref=(0.015, 1.0), solimp=(0.85, 0.85, 0.001, 0.5, 2.0), contype=1, conaffinity=2)  # fmt: skip
    scene.add_text(name="supermimic_reorient/hand", data=hand)
    return Scene(scene, torch_stream=True, nconmax=180, njmax=1500)


class Control(Component):
    """The PD targets (`Task.ema` of the action) and the task memory, which each step's goal logic and cage advance."""

    def __init__(self, env: Env):
        n, dev, mjm = env.num_envs, env.device, env.sim.mjm
        hand = env.sim.text("supermimic_reorient/hand")
        abd = (
            {f"right_finger{i}_joint2" for i in range(1, 6)}
            if hand == "wuji1"  # Wuji Hand 1's: each finger's joint 2
            else set(end_effectors.hand_module(hand).DEX_ABD_RIGHT.values())
        )
        names = [mjm.body(i).name for i in range(mjm.nbody)]
        self.env = env
        self.task = Task(mjm, dev, _home(hand)[0], [mjm.joint(j).name[5:] in abd for j in range(mjm.nu)])
        """The task logic on palm-frame states, for the hand the scene's text `supermimic_reorient/hand` names."""
        self.palm, self.cube = names.index("mount"), names.index("cube")
        """The mount's body id (the palm frame) and the cube's."""
        self.hand = [i for i, s in enumerate(names) if s.startswith("hand/")]
        """The hand's body ids: the cage's."""
        nj = self.task.nj
        self.m = {k: torch.zeros(n, size, device=dev) for k, size in self.task.memory.items()}
        """The memory after the last step or reset (see `Task.memory`)."""
        self.x, self.g = torch.zeros(n, 2 * nj + 18, device=dev), torch.zeros(n, 3, device=dev)
        """The palm-frame state and gravity after the last step or reset."""
        self.x0, self.m0, self.c, self.action = (
            self.x,
            self.m,
            torch.zeros(n, nj, device=dev),
            torch.zeros(n, nj, device=dev),
        )
        """The last step's start: its state, memory, PD targets and action, which the reward reads."""
        self.reached = torch.zeros(n, dtype=torch.bool, device=dev)
        """Each world's goal reached in the last step."""
        self.reward = torch.zeros(n, device=dev)
        """The task's reward of the last step (`Task.reward`), per second."""
        self.dropped = torch.zeros(n, dtype=torch.bool, device=dev)
        """The cube out of the cage for too long (the counter before the step), or the state non-finite."""
        self.frames = torch.zeros(n, 3, sum(self.task.frame), device=dev)
        """The last 3 observation frames (`Task.observation`), oldest first."""

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's PD targets `c`: `Action(Control.targets, device="hand")`."""
        self.action, self.c = action, self.task.ema(action, self.m)
        return self.c

    def reset_scene(self, env: Env, mask: torch.Tensor):
        """The masked worlds, at rest: the hand pitched U(-0.4, 0.1) rad, joints a bit open, cube turned at random."""
        n, dev, m, d, task = env.num_envs, env.device, mask[:, None], env.sim.data.torch, self.task
        env.sim.reset(wp.from_torch(mask.int()))
        pitch = torch.empty(n, device=dev).uniform_(-0.4, 0.1)
        dq = torch.stack([torch.cos(pitch / 2), 0 * pitch, torch.sin(pitch / 2), 0 * pitch], -1)
        root_quat = torch.tensor(SPEC.root_quat, device=dev).expand(n, 4)
        d.mocap_quat[:, 0] = torch.where(m, Task.quat_mul(root_quat, dq), d.mocap_quat[:, 0])
        nj = task.nj
        q = task.q0 + torch.empty(n, nj, device=dev).uniform_(-0.3, -0.1) * task.open  # abduction left as it is
        d.qpos[:, :nj] = torch.where(m, q.clamp(task.lo, task.hi), d.qpos[:, :nj])
        cube_q = nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
        cube_p = torch.tensor(SPEC.cube_pos, device=dev) + torch.empty(n, 3, device=dev).uniform_(-0.01, 0.01)
        d.qpos[:, nj : nj + 7] = torch.where(m, torch.cat([cube_p, cube_q], -1), d.qpos[:, nj : nj + 7])
        d.qvel[:] = torch.where(m, 0.0, d.qvel)

    def task_reward(self, env: Env) -> torch.Tensor:
        """`reward`: the task's reward of the last step, per second."""
        return self.reward

    def ended(self, env: Env) -> torch.Tensor:
        """`dropped`: the cube out of the cage for too long, or the state non-finite."""
        return self.dropped

    def step(self, env: Env):
        m, d = self.m, env.sim.data.torch
        palm, cube = self.palm, self.cube
        # the cage: the cube's center vs the box around the palm and the finger links (palm frame; stale by a substep)
        pq = d.xquat[:, palm, None]
        hand = Task.rotate(Task.quat_conj(pq), d.xpos[:, self.hand] - d.xpos[:, palm, None])
        p = Task.rotate(Task.quat_conj(pq[:, 0]), d.xpos[:, cube] - d.xpos[:, palm])
        lo, hi = hand.amin(1) - 0.01, hand.amax(1) + self.task.margin
        outside = ((lo - p).relu() + (p - hi).relu()).sum(-1, keepdim=True) > 0
        cage = torch.where(outside, m["cage"] + 1, (m["cage"] - 0.5).clamp(min=0)).clamp(max=SPEC.max_count)
        self.x0, self.m0 = self.x, m
        self.x, self.g = self.state(env)
        m = dict(m, c1=self.c, c2=m["c1"], a1=self.action, a2=m["a1"], cage=cage, age=m["age"] + 1)
        self.m, reached = self.task.command(self.x, m, Task.random_rotation(env.num_envs, env.device), soft=False)
        self.reached = reached > 0.5
        self.reward = self.task.reward(self.x0, self.x, self.m0, self.c)[0] / SPEC.dt
        self.dropped = (self.m0["cage"][:, 0] >= SPEC.max_outside) | ~torch.isfinite(self.x).all(-1)
        self.frames = torch.cat([self.frames[:, 1:], self.task.observation(self.x, self.m)[:, None]], 1)

    def reset(self, mask: torch.Tensor):
        n, dev, m = self.env.num_envs, self.env.device, mask[:, None]
        fresh = {"c1": self.task.q0, "c2": self.task.q0, "goal": Task.random_rotation(n, dev).flatten(1)}
        memory = {k: torch.where(m, fresh.get(k, 0.0), v) for k, v in self.m.items()}
        self.x, self.g = self.state(self.env)
        command, _ = self.task.command(self.x, memory, Task.random_rotation(n, dev), soft=False)  # the first goal step
        self.m = {k: torch.where(m, command[k], v) for k, v in memory.items()}
        frame = self.task.observation(self.x, self.m)[:, None]
        self.frames = torch.where(mask[:, None, None], frame, self.frames)

    def history(self, env: Env) -> torch.Tensor:
        """The policy's observation: the last 3 frames, value after value."""
        return self.task.flat_history(self.frames)

    def state(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """The palm-frame state (joints, speeds, the cube's position, rotation, velocities: 2 nj + 18) and gravity."""
        d, nj = env.sim.data.torch, self.task.nj
        inv = Task.quat_conj(d.mocap_quat[:, 0])
        cube_q = Task.quat_mul(inv, d.qpos[:, nj + 3 : nj + 7])
        x = torch.cat([d.qpos[:, :nj], d.qvel[:, :nj], Task.rotate(inv, d.qpos[:, nj : nj + 3] - d.mocap_pos[:, 0]),
                       Task.quat_matrix(cube_q).flatten(1), Task.rotate(inv, d.qvel[:, nj : nj + 3]),
                       Task.rotate(cube_q, d.qvel[:, nj + 3 : nj + 6])], -1)  # fmt: skip
        return x, Task.rotate(inv, torch.tensor([0.0, 0.0, -1.0], device=env.device))


SUPERMIMIC_REORIENT = EnvConfig(
    num_envs=1024,
    dt=SPEC.dt,  # 2 physics steps of 10 ms
    scene=build_scene,
    devices={"hand": SimDriver},
    actions=Action(Control.targets, device="hand"),
    observations={"policy": [Observation(Control.history)]},
    components={"action": Control},
    rewards={"reward": Reward(Control.task_reward, weight=1.0)},
    terminations={
        "dropped": Termination(Control.ended),
        "timeout": Termination(mdp.time_out, time_out=True, steps=round(60.0 / SPEC.dt)),
    },
    resets={"scene": Reset(Control.reset_scene)},
)
"""The hand (`build_scene`'s `hand`) and the cube at 50 Hz, 60 s episodes; `env.component(Control)`: its memory."""


__all__ = ["SPEC", "SUPERMIMIC_REORIENT", "WUJI", "Control", "Task", "build_scene"]
