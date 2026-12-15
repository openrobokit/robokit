"""Type a requested sequence by pressing physical keys with an SO-101 arm."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.arms import so101
from robokit.env import Action, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene


@dataclass(frozen=True)
class Board:
    """Keyboard dimensions, switch parameters, and sequence limits."""

    pitch: float = 0.01938
    gap: float = 0.00195
    case: float = 0.01143
    cap: float = 0.00950
    clearance: float = 0.00482
    pitch_angle: float = 0.0973
    travel: float = 0.00336
    upper: float = 0.00020
    mass: float = 0.020
    width: int = 5
    backspace: int = 13
    key_count: int = 108


BOARD = Board()


def _row(
    keys: List[Tuple[str, float, float, float, float]],
    y: float,
    labels: str,
    widths: Optional[Dict[str, float]] = None,
    *,
    start: float = 0.0,
    gaps: Optional[Dict[int, float]] = None,
):
    """Append a row's keys, left to right from `start`: their labels, centers and extents, in ANSI key units."""
    labels_by_name = {"LShift": "Shift", "RShift": "Shift", "Semicolon": ";", "Quote": "'", "Backslash": chr(92)}
    widths, gaps = widths or {}, gaps or {}
    x = start
    for i, label in enumerate(labels.split()):
        x += gaps.get(i, 0.0)
        width = widths.get(label, 1.0)
        keys.append((labels_by_name.get(label, label), x + width / 2, y + 0.5, width, 1.0))
        x += width


def _key_layout() -> Tuple[Tuple[str, float, float, float, float], ...]:
    """The ordered labels, centers and extents, in ANSI key units."""
    keys = []
    _row(keys, 4, "` 1 2 3 4 5 6 7 8 9 0 - = Backspace", {"Backspace": 2})
    _row(keys, 3, "Tab Q W E R T Y U I O P [ ] Backslash", {"Tab": 1.5, "Backslash": 1.5})
    _row(keys, 2, "Caps A S D F G H J K L Semicolon Quote Enter", {"Caps": 1.75, "Enter": 2.25})
    _row(keys, 1, "LShift Z X C V B N M , . / RShift", {"LShift": 2.25, "RShift": 2.75})
    _row(
        keys,
        0,
        "Ctrl Meta Alt Space Alt Fn Menu Ctrl",
        {"Ctrl": 1.25, "Meta": 1.25, "Alt": 1.25, "Fn": 1.25, "Menu": 1.25, "Space": 6.25},
    )
    _row(keys, 5, "Esc F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12", gaps={1: 1.0, 5: 0.5, 9: 0.5})
    for y, labels in (
        (5, "Prt Scr Pause"),
        (4, "Ins Home PgUp"),
        (3, "Del End PgDn"),
        (1, "Up"),
        (0, "Left Down Right"),
    ):
        _row(keys, y, labels, start=17.25 if labels == "Up" else 16.25)
    _row(keys, 4, "Num / * -", start=20.25)
    _row(keys, 3, "7 8 9", start=20.25)
    keys.append(("+", 23.75, 3.0, 1.0, 2.0))
    _row(keys, 2, "4 5 6", start=20.25)
    _row(keys, 1, "1 2 3", start=20.25)
    keys.append(("Enter", 23.75, 1.0, 1.0, 2.0))
    _row(keys, 0, "0 .", {"0": 2.0}, start=20.25)
    _row(keys, 5, "Calc Shot Lock Vol", start=20.25)
    return tuple(keys)


def build_scene() -> Scene:
    """Spring-loaded keys on 19 keyboard decks, a scene each, the SO-101 (entity `arm`), each deck's `key_levels`."""
    source = mjcf_scene.build_scene_spec(timestep=0.005)
    source.compiler.degree = False
    source.option.iterations, source.option.ls_iterations = 100, 15
    so101.add_arm(source, 0)
    source.body("arm/jaw").add_site(name="press_tip", pos=(0, 0, -0.063), size=(0.003, 0, 0), group=3)
    for geom in source.geoms:
        geom.conaffinity = 1 if geom.name == "floor" else 2
        geom.contype = 2 if geom.name == "floor" else 1
    for body in source.bodies:
        if body.name.startswith("arm/") and body.geoms:
            part = body.name.removeprefix("arm/")
            mjcf_scene.build_contact_sensor(
                source,
                f"robot_contact_{part}_force",
                (mujoco.mjtObj.mjOBJ_BODY, body.name),
                data=("force",),
                reduce="netforce",
            )
    layout = _key_layout()
    if len(layout) != BOARD.key_count or layout[BOARD.backspace][0] != "Backspace":
        raise ValueError("Expected 108 keys with Backspace at slot 13")

    rng = np.random.default_rng(101)
    models, levels = [], []
    for i in range(19):
        spec = source.copy()
        relative = rng.uniform(0, 1)
        board = (
            BOARD
            if i == 0
            else Board(
                pitch=float(rng.uniform(0.0186, 0.0194)),
                gap=float(rng.uniform(0.0015, 0.0027)),
                case=0.004 + 0.008 * relative,
                cap=0.002 + 0.0095 * relative,
                clearance=0.00075 + 0.0046 * relative,
                pitch_angle=float(rng.uniform(0.025, 0.12)),
                travel=0.0007 + 0.00355 * relative,
                upper=0.00005 + 0.00015 * relative,
                mass=0.0058 + 0.0265 * relative,
            )
        )
        root = spec.worldbody.add_body(
            name="keyboard",
            mocap=True,
            pos=(0.285, 0, 0.01),
            quat=(math.sqrt(0.5), 0, 0, -math.sqrt(0.5)),
        )
        deck = root.add_body(name="deck", quat=(math.cos(board.pitch_angle / 2), math.sin(board.pitch_angle / 2), 0, 0))
        deck.add_geom(
            name="keyboard_case",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(12.5 * board.pitch, 3.35 * board.pitch, board.case / 2),
            rgba=(0.2, 0.23, 0.28, 1),
            contype=2,
            conaffinity=1,
            group=0,
        )
        height = board.case / 2 + board.clearance + board.cap / 2
        stroke = board.travel + board.upper
        stiffness = max(35.0, board.mass * 9.81 / (0.1 * stroke))
        damping = 0.7 * math.sqrt(stiffness * board.mass)
        for k, (_, x, y, width, length) in enumerate(layout):
            name = f"key_{k:03d}"
            key = deck.add_body(name=name, pos=((x - 12.125) * board.pitch, (y - 3) * board.pitch, height))
            key.add_joint(
                name=name,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=(0, 0, 1),
                range=(-board.travel, board.upper),
                stiffness=(stiffness, 0, 0),
                damping=(damping, 0, 0),
            )
            footprint = (width * board.pitch - board.gap, length * board.pitch - board.gap, board.cap)
            key.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=tuple(max(0.0005, side / 2 - 0.0015) for side in footprint),
                mass=board.mass,
                rgba=(0.8, 0.82, 0.85, 1) if k < 61 else (0.58, 0.62, 0.68, 1),
                contype=2,
                conaffinity=1,
                friction=(0.6, 0.01, 0.001),
            )
        models.append(spec)
        levels.append((board.upper - board.travel) / 2)
    for spec in models:  # each deck's press level: halfway along its keys' travel
        spec.add_numeric(name="key_levels", data=levels)
    return Scene(models, torch_stream=True, nconmax=600, njmax=600)  # the decks' worlds in turn


class Typing(Component):
    """Track a fixed-width target and typed buffer, physical press edges, and prefix records."""

    def __init__(self, env: Env):
        n, k, w, device = env.num_envs, BOARD.key_count, BOARD.width, env.device
        self.target = torch.full((n, w), -1, dtype=torch.long, device=device)
        self.typed = torch.full_like(self.target, -1)
        self.previous = torch.zeros((n, k), dtype=torch.bool, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.high = torch.zeros(n, dtype=torch.long, device=device)
        self.low = torch.zeros_like(self.high)
        self.progress = torch.zeros(n, device=device)
        self.solved = torch.zeros_like(self.fresh)
        self.columns = torch.arange(w, device=device)
        self.slots = torch.arange(k, device=device)
        mjm, qpos = env.sim.mjm, env.sim.data.torch.qpos
        self.keys = torch.tensor([mjm.body(f"key_{i:03d}").id for i in range(k)], device=device)
        """Each key's body."""
        self.key_joints = torch.tensor([int(mjm.joint(f"key_{i:03d}").qposadr[0]) for i in range(k)], device=device)
        """Each key's `qpos` address."""
        levels = qpos.new_tensor(mjm.numeric("key_levels").data)
        counts = torch.bincount(torch.arange(n, device=device) % len(levels), minlength=len(levels))
        self.level = levels.repeat_interleave(counts)[:, None]
        """Each world's press level `(num_envs, 1)` (m), its deck's of the MJCF's `key_levels`."""

    def prefix(self) -> torch.Tensor:
        """Count only the contiguous correct prefix, stopping before either buffer's padding."""
        equal = (self.target >= 0) & (self.target == self.typed)
        return equal.long().cumprod(dim=1).sum(dim=1)

    def sample(self, env: Env, mask: torch.Tensor):
        """Draw new target and prefilled words in the selected worlds."""
        n, w, device = env.num_envs, BOARD.width, env.device
        length = torch.randint(1, w + 1, (n, 1), device=device)
        prefix_length = torch.randint(w + 1, (n, 1), device=device)
        slots = torch.randint(BOARD.key_count - 1, (n, w), device=device)
        target = slots + (slots >= BOARD.backspace)
        extras = torch.randint(BOARD.key_count - 1, (n, w), device=device)
        extras = extras + (extras >= BOARD.backspace)
        match = (torch.rand((n, w), device=device) < 0.5) & (self.columns < length)
        typed = torch.where(match, target, extras)
        last = (self.columns == length - 1) & (length == prefix_length)
        other = (slots + torch.randint(1, BOARD.key_count - 1, (n, w), device=device)) % (BOARD.key_count - 1)
        wrong = other + (other >= BOARD.backspace)
        typed = torch.where(last, wrong, typed)
        self.target.copy_(torch.where(mask[:, None], torch.where(self.columns < length, target, -1), self.target))
        self.typed.copy_(torch.where(mask[:, None], torch.where(self.columns < prefix_length, typed, -1), self.typed))
        prefix = self.prefix()
        self.high.copy_(torch.where(mask, prefix, self.high))
        self.low.copy_(torch.where(mask, prefix, self.low))
        self.fresh.logical_or_(mask)
        self.progress.masked_fill_(mask, 0)
        self.solved.masked_fill_(mask, False)

    def record(self, env: Env):
        """Consume each newly depressed key once, with Backspace processed before simultaneous typing."""
        prefix = self.prefix()
        self.progress.copy_((prefix > self.high).float() - (prefix < self.low).float())
        self.high.copy_(torch.maximum(prefix, self.high))
        self.low.copy_(torch.minimum(prefix, self.low))
        self.solved.copy_((self.target == self.typed).all(dim=1))
        d = env.sim.data.torch.qpos[:, self.key_joints]
        depressed = d < self.level
        edges = depressed & ~self.previous & ~self.fresh[:, None]
        self.previous.copy_(depressed)
        self.fresh.zero_()
        length = (self.typed >= 0).sum(dim=1) - edges[:, BOARD.backspace].long()
        length = length.clamp_min(0)
        letters = torch.where(edges & (self.slots != BOARD.backspace), self.slots, BOARD.key_count)
        appends = letters.topk(BOARD.width, dim=1, largest=False, sorted=True).values
        tail = (self.columns - length[:, None]).clamp_min(0)
        new = appends.gather(1, tail)
        self.typed.copy_(
            torch.where(self.columns < length[:, None], self.typed, torch.where(new < BOARD.key_count, new, -1))
        )

    def key_positions(self, env: Env) -> torch.Tensor:
        """Return the positions of all 108 switches in the SO-101's base frame."""
        world = env.sim.data.torch.xpos[:, self.keys]
        return torch.stack((world[..., 1], -world[..., 0], world[..., 2]), dim=2).flatten(1).clamp(-2, 2)

    def onehot(self, env: Env, word: str) -> torch.Tensor:
        """One-hot target or typed key slots, with zero rows at padding."""
        slots = self.target if word == "target" else self.typed
        return (slots[:, :, None] == self.slots).float().flatten(1)

    def complete(self, env: Env) -> torch.Tensor:
        """The target and typed key slots agree, including sequence length."""
        return self.solved

    def prefix_progress(self, env: Env) -> torch.Tensor:
        """Reward new best prefixes and penalize new worst prefixes."""
        return self.progress


class HoverReset(Component):
    """Randomize the board pose, then place the arm near the next key using a bounded IK solve."""

    def __init__(self, env: Env, typing: Typing):
        self.typing = typing
        self.low, self.high = env.sim.entity("arm").data.soft_joint_pos_limits.T
        self.eye = torch.eye(3, device=env.device)
        self.ids = env.sim.mjm.actuator_trnid[:5, 0].tolist()
        self.rows = torch.arange(env.num_envs, device=env.device)

    def place(self, env: Env, mask: torch.Tensor):
        """Start the arm above the first required switch in the selected worlds."""
        n, device = env.num_envs, env.device
        data = env.sim.data.torch
        mocap = int(env.sim.mjm.body("keyboard").mocapid[0])
        samples = torch.rand((n, 3), device=device)
        position = torch.zeros_like(samples)
        position[:, 0] = 0.285
        position[:, 2] = 0.025 + 0.035 * samples[:, 0]
        yaw = -math.pi / 4 + 0.1 * (samples[:, 1] - 0.5)
        roll = 0.375 * samples[:, 2]
        c, s = yaw.cos(), yaw.sin()
        q_wxyz = torch.stack((c * roll.cos(), c * roll.sin(), s * roll.sin(), s * roll.cos()), dim=1)
        data.mocap_pos[:, mocap].copy_(torch.where(mask[:, None], position, data.mocap_pos[:, mocap]))
        data.mocap_quat[:, mocap].copy_(torch.where(mask[:, None], q_wxyz, data.mocap_quat[:, mocap]))

        typing = self.typing
        prefix = typing.prefix().clamp_max(BOARD.width - 1)
        extra = (typing.typed >= 0).sum(dim=1) > prefix
        slot = torch.where(extra, BOARD.backspace, typing.target[self.rows, prefix]).clamp_min(0)
        q = (0.5 * torch.rand((n, 6), device=device) - 0.25).clamp(self.low, self.high)
        qpos = data.qpos[:, :6]
        qpos.copy_(torch.where(mask[:, None], q, qpos))
        env.sim.kinematics()
        goal = data.xpos[:, typing.keys][self.rows, slot].clone()
        goal[:, 2] += 0.02
        budget = torch.randint(1, 5, (n,), device=device)
        tip = env.sim.mjm.site("press_tip").id
        for i in range(4):
            xyz = data.site_xpos[:, tip]
            axis, anchor = data.xaxis[:, self.ids], data.xanchor[:, self.ids]
            J = torch.linalg.cross(axis, xyz[:, None] - anchor).transpose(1, 2)
            JT = J.transpose(1, 2)
            solution, _ = torch.linalg.solve_ex(J @ JT + 0.0025 * self.eye, (goal - xyz).unsqueeze(2))
            delta = (JT @ solution).squeeze(2).clamp(-0.2, 0.2)
            update = (qpos[:, :5] + delta).clamp(self.low[:5], self.high[:5])
            qpos[:, :5].copy_(torch.where((mask & (i < budget))[:, None], update, qpos[:, :5]))
            env.sim.kinematics()
        data.ctrl.copy_(torch.where(mask[:, None], qpos, data.ctrl))


def proprioception(env: Env) -> torch.Tensor:
    """Return the last command, six joint positions and six joint velocities."""
    robot = env.sim.entity("arm").data
    return torch.cat((env.action, robot.joint_pos, robot.joint_vel), dim=1)


def abnormal(env: Env) -> torch.Tensor:
    """Detect joint velocities above the arm's motion limits."""
    return (env.sim.entity("arm").data.joint_vel.abs() > 30).any(dim=1)


def excessive_contact(env: Env) -> torch.Tensor:
    """End an episode after a robot body experiences a net contact force above 20 N."""
    return (env.sim.contact("robot_contact").data.force.norm(dim=-1) > 20).any(dim=1)


def mechanical_power(env: Env) -> torch.Tensor:
    """Sum the absolute joint power at each position drive."""
    d = env.sim.data.torch
    power = (d.qvel[:, :6] * d.qfrc_actuator[:, :6]).abs().sum(dim=1)
    return torch.where(power.isfinite(), power, 0)


SO101_KEYBOARD = EnvConfig(
    num_envs=4096,
    dt=0.04,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(mdp.relative_target, device="arm", scale=0.02, entity="arm"),
    components={"typing": Typing, "hover": HoverReset},
    observations={
        "policy": [Observation(Typing.onehot, word="target"), Observation(Typing.onehot, word="typed")],
        "proprio": [Observation(proprioception)],
        "perception": [Observation(Typing.key_positions)],
    },
    rewards={
        "typing_progress": Reward(Typing.prefix_progress, weight=2.0),
        "success": Reward(Typing.complete, weight=50.0),
        "mechanical_power": Reward(mechanical_power, weight=-0.0005),
        "abnormal": Reward(abnormal, weight=-10.0),
    },
    terminations={
        "success": Termination(Typing.complete),
        "abnormal_robot": Termination(abnormal),
        "excessive_contact": Termination(excessive_contact),
        "timeout": Termination.after_steps(150),
    },
    resets={"keyframe": Reset(mdp.reset_sim), "typing": Reset(Typing.sample), "hover": Reset(HoverReset.place)},
    events={"typing": Event(Typing.record)},
)


__all__ = ["SO101_KEYBOARD"]
