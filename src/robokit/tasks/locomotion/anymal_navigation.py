"""Navigate ANYmal C to a planar position and heading using frozen gait and actuator models."""

import hashlib
import math
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch

from robokit import mdp
from robokit.assets import ROBOKIT_HOME
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import Sim, SimDriver
from robokit.tasks.locomotion.anymal_velocity import build_scene as build_anymal_velocity


_JOINTS = tuple(f"{leg}_{role}" for role in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH"))
_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab"


def _checkpoint(path: Optional[Path], asset: str, sha256: str) -> Path:
    if path is not None:
        return path
    folder = ROBOKIT_HOME / "policies" / "anymal_c"
    path = folder / Path(asset).name
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temporary:
            staged = Path(temporary) / path.name
            with urllib.request.urlopen(f"{_ASSET_ROOT}/{asset}", timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != sha256:
                raise ValueError(f"Checksum mismatch for {asset}")
            staged.write_bytes(payload)
            staged.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def build_scene() -> Scene:
    """The existing ANYmal articulation on flat ground, with direct torque drives at 5 ms."""
    scene = build_anymal_velocity(timestep=0.005, effort_drive=True)
    scene.options["step_refresh"] = True
    return scene


def _driver(sim: Sim) -> SimDriver:
    return SimDriver(sim, tuple(f"robot/{name}" for name in _JOINTS))


class Locomotion(Component):
    """Translate a held planar twist into position targets at 50 Hz and motor torques at 200 Hz."""

    def __init__(self, env: Env, policy: Optional[Path] = None, actuator: Optional[Path] = None, noise: bool = True):
        policy = _checkpoint(
            policy,
            "Policies/ANYmal-C/Blind/policy.pt",
            "8cb6cfe8987bbd8da5da4031aa3ffee9e09cc644d140febd25371b84a97ac555",
        )
        actuator = _checkpoint(
            actuator,
            "ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
            "21e596737788d7328f28513643e88775a62ef60bf31bdbd0b8fc796928bdb135",
        )
        self.policy = torch.jit.load(str(policy), map_location=env.device).eval()
        self.actuator = torch.jit.load(str(actuator), map_location=env.device).eval()
        robot = env.sim.entity("robot")
        self.joints = [robot.joint_names.index(name) for name in _JOINTS]
        self.home = robot.data.default_joint_pos[self.joints]
        self.residual = torch.zeros((env.num_envs, len(self.joints)), device=env.device)
        weights = self.actuator.lstm.state_dict()
        self.layers, self.width = len(weights) // 4, weights["weight_hh_l0"].shape[1]
        shape = (env.num_envs, self.layers, len(self.joints), self.width)
        self.hidden = torch.zeros(shape, device=env.device)
        self.cell = torch.zeros_like(self.hidden)
        self.base_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.noise = noise

    def reset(self, mask: torch.Tensor):
        self.residual.masked_fill_(mask[:, None], 0)
        self.hidden.masked_fill_(mask[:, None, None, None], 0)
        self.cell.masked_fill_(mask[:, None, None, None], 0)
        self.base_contact.masked_fill_(mask, False)

    def fell(self, env: Env) -> torch.Tensor:
        """Detect base contact above the threshold in the three latest physics steps."""
        return self.base_contact | (mdp.contact_force(env, sensor="body_contact", force=1.0) > 0)

    @torch.no_grad()
    def torque(self, env: Env, command: torch.Tensor) -> torch.Tensor:
        """Infer the gait on every fourth interval and read fresh joint feedback for each motor step."""
        robot = env.sim.entity("robot").data
        q, qd = robot.joint_pos[:, self.joints], robot.joint_vel[:, self.joints]
        if env.sim_interval == env.config.sim_steps - 2:
            self.base_contact.copy_(mdp.contact_force(env, sensor="body_contact", force=1.0) > 0)
        elif env.sim_interval == env.config.sim_steps - 1:
            self.base_contact.logical_or_(mdp.contact_force(env, sensor="body_contact", force=1.0) > 0)
        if env.sim_interval % 4 == 0:
            features = (
                (robot.root_link_lin_vel_b, 0.1),
                (robot.root_link_ang_vel_b, 0.2),
                (robot.projected_gravity_b, 0.05),
                (command, 0.0),
                (q - self.home, 0.01),
                (qd, 1.5),
                (torch.where(env.steps[:, None] == 0, 0.0, self.residual), 0.0),
            )
            inputs = [
                value + scale * (2 * torch.rand_like(value) - 1) if self.noise and scale else value
                for value, scale in features
            ]
            self.residual.copy_(self.policy(torch.cat(inputs, dim=1)))
        error = self.home + 0.5 * self.residual - q
        motor_input = torch.stack((error, qd), dim=-1).reshape(-1, 1, 2)
        hidden = self.hidden.transpose(0, 1).reshape(self.layers, -1, self.width)
        cell = self.cell.transpose(0, 1).reshape_as(hidden)
        effort, (hidden, cell) = self.actuator(motor_input, (hidden, cell))
        self.hidden.copy_(hidden.reshape(self.layers, env.num_envs, len(self.joints), self.width).transpose(0, 1))
        self.cell.copy_(cell.reshape(self.layers, env.num_envs, len(self.joints), self.width).transpose(0, 1))
        speed = qd.clamp(-12.5, 12.5)
        minimum = (-120 * (1 + speed / 7.5)).clamp_min(-80)
        maximum = (120 * (1 - speed / 7.5)).clamp_max(80)
        return effort.reshape_as(qd).clamp(min=minimum, max=maximum)


class Goal(Component):
    """An episode's target position at walking height and a target heading in the world."""

    def __init__(self, env: Env):
        self.position = torch.zeros((env.num_envs, 3), device=env.device)
        self.heading = torch.zeros(env.num_envs, device=env.device)

    def reset(self, mask: torch.Tensor):
        target = 6 * torch.rand_like(self.position[:, :2]) - 3
        heading = math.pi * (2 * torch.rand_like(self.heading) - 1)
        self.position[:, :2].copy_(torch.where(mask[:, None], target, self.position[:, :2]))
        self.position[:, 2].masked_fill_(mask, 0.6)
        self.heading.copy_(torch.where(mask, heading, self.heading))

    def observe(self, env: Env) -> torch.Tensor:
        """Return position error in the heading frame and the wrapped desired turn."""
        robot = env.sim.entity("robot").data
        dx, dy, dz = (self.position - robot.root_link_pos_w).unbind(1)
        angle = robot.heading_w
        c, s = angle.cos(), angle.sin()
        difference = self.heading - angle
        return torch.stack((c * dx + s * dy, c * dy - s * dx, dz, torch.atan2(difference.sin(), difference.cos())), 1)

    def score(self, env: Env) -> torch.Tensor:
        """Reward approaching and aligning to the destination."""
        command = self.observe(env)
        distance = command[:, :3].norm(dim=1)
        return 1 - 0.5 * ((distance / 2).tanh() + (distance / 0.2).tanh()) - 0.2 * command[:, 3].abs()


def fall(env: Env) -> torch.Tensor:
    """Flag the worlds whose base touched the ground this step."""
    return env.terminated


ANYMAL_C_NAVIGATION = EnvConfig(
    num_envs=1024,
    dt=0.2,
    sim_steps=40,
    scene=build_scene,
    devices={"robot": _driver},
    actions=Action(Locomotion.torque, device="robot", names=("forward_speed", "lateral_speed", "yaw_rate")),
    observations={
        "policy": [
            Observation(mdp.base_lin_vel, pure=True),
            Observation(mdp.projected_gravity, pure=True),
            Observation(Goal.observe, pure=True),
        ],
        "critic": [
            Observation(mdp.base_lin_vel, pure=True),
            Observation(mdp.projected_gravity, pure=True),
            Observation(Goal.observe, pure=True),
        ],
    },
    rewards={"navigation": Reward(Goal.score, weight=1), "fall": Reward(fall, weight=-400)},
    terminations={
        "base_contact": Termination(Locomotion.fell),
        "timeout": Termination.after_steps(40),
    },
    resets={"sim": Reset(mdp.reset_sim), "root": Reset(mdp.reset_base, xy=0.5, yaw=3.14, velocity=0.0)},
    components={"locomotion": Locomotion, "goal": Goal},
)
