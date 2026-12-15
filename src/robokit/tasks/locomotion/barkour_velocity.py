"""The Barkour vB quadruped tracks planar velocity commands and recovers from horizontal kicks."""

import math

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene


def build_scene() -> Scene:
    """Build the Barkour vB joint geometry and rubber feet with primitive masses (sensor "feet")."""
    spec = mjcf_scene.build_scene_spec(timestep=0.002)
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.iterations, spec.option.ls_iterations = 1, 5
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    torso = spec.worldbody.add_body(name="robot/torso")
    torso.add_freejoint(name="robot/root")
    palette = ((0.95, 0.50, 0.12, 1.0), (0.35, 0.64, 0.44, 1.0))
    torso.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.23, 0.085, 0.055),
        rgba=(0.43, 0.50, 0.66, 1),
        mass=6.04,
        contype=0,
        conaffinity=0,
    )
    for side, y_sign in (("left", 1), ("right", -1)):
        for end, x_sign in (("front", 1), ("hind", -1)):
            leg = f"{end}_{side}"
            root = (0.172 * x_sign, 0.09 * y_sign, 0)
            hip_offset = (0.065 * x_sign, 0.031 * y_sign, 0)
            knee_offset = (-0.19, 0.07 * y_sign, 0)
            foot_offset = (0.214, 0, -0.078)
            parts = (
                ("abduction", root, (-y_sign, 0, 0), hip_offset, 0.027, 0.787, (-1.05, 1.05)),
                ("hip", hip_offset, (0, -1, 0), knee_offset, 0.023, 1.155, (-1.55, 3.03)),
                ("knee", knee_offset, (0, 1, 0), foot_offset, 0.015, 0.171, (0, 2.44)),
            )
            body = torso
            for name, pos, axis, end_pos, radius, mass, bounds in parts:
                name = f"robot/{name}_{leg}"
                body = body.add_body(name=f"{name}_link", pos=pos)
                body.add_joint(name=name, axis=axis, range=bounds, damping=0.5239, armature=0.011)
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=(radius, 0, 0),
                    fromto=(0, 0, 0, *end_pos),
                    rgba=palette[int(side == "right")],
                    mass=mass,
                    contype=0,
                    conaffinity=0,
                )
                servo = spec.add_actuator(
                    name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, forcerange=(-18, 18)
                )
                servo.set_to_position(kp=35.0, kv=0.5)
            foot = f"robot/foot_{leg}"
            body.add_site(name=foot, pos=foot_offset)
            body.add_geom(
                name=foot,
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=foot_offset,
                size=(0.0175, 0, 0),
                mass=0.0,
                friction=(0.8, 0.02, 0.01),
                solimp=(0.015, 1.0, 0.031, 0.5, 2.0),
                contype=0,
                conaffinity=1,
                rgba=(0.12, 0.15, 0.2, 1),
            )
            kind = mujoco.mjtObj.mjOBJ_GEOM
            mjcf_scene.build_contact_sensor(spec, f"feet_{leg}_found", (kind, foot), (kind, "floor"), data=("found",))
    home = (0.0, 0.5, 1.0) * 4
    spec.add_key(name="home", qpos=(0, 0, 0.28, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=8, njmax=64)


class Command(Component):
    """Store a planar command, a 15-frame actor history, and the parameters for periodic kicks."""

    def __init__(self, env: Env):
        n, device = env.num_envs, env.device
        self.command = torch.zeros(n, 3, device=device)
        self.next_command = torch.zeros_like(self.command)
        self.frames = torch.zeros(n, 15, 31, device=device)
        self.wait = torch.ones(n, 1, device=device)
        self.duration = torch.ones_like(self.wait)
        self.kick_speed = torch.zeros_like(self.wait)
        self.direction = torch.zeros(n, 2, device=device)
        self.contact = torch.zeros(n, 4, device=device, dtype=torch.bool)
        self.air_time = torch.zeros(n, 4, device=device)
        self.landing_reward = torch.zeros(n, device=device)
        self.bounds = torch.tensor(((-0.7, -1.0, 0.05) * 4, (0.52, 2.1, 2.1) * 4), device=device)
        self.noise = 0.05

    def draw(self, env: Env) -> torch.Tensor:
        """Sample the three joystick axes uniformly."""
        u = torch.rand(env.num_envs, 3, device=env.device)
        return u * u.new_tensor((2.1, 1.6, 1.4)) + u.new_tensor((-0.6, -0.8, -0.7))

    def sample(self, env: Env, mask: torch.Tensor):
        select = mask[:, None]
        sample = torch.rand(env.num_envs, 3, device=env.device)
        self.wait.copy_(torch.where(select, (50 + 100 * sample[:, :1]).floor(), self.wait))
        self.duration.copy_(torch.where(select, (1 + 9 * sample[:, 1:2]).floor(), self.duration))
        self.kick_speed.copy_(torch.where(select, 0.1 + 0.9 * sample[:, 2:], self.kick_speed))
        self.direction.masked_fill_(select, 0)
        self.contact.masked_fill_(select, False)
        self.air_time.masked_fill_(select, 0.0)
        self.landing_reward.masked_fill_(mask, 0.0)
        self.command.copy_(torch.where(select, self.draw(env), self.command))
        self.next_command.copy_(torch.where(select, self.command, self.next_command))
        self.frames.masked_fill_(select[:, :, None], 0.0)
        first = self.noise * (2 * torch.rand_like(self.frames[:, 0]) - 1)
        first[:, 3] += 1.0
        first[:, 4:7] += self.command * self.command.new_tensor((2.0, 2.0, 0.25))
        self.frames[:, 0].copy_(torch.where(select, first, self.frames[:, 0]))

    def step(self, env: Env):
        data = env.sim.entity("robot").data
        self.command.copy_(self.next_command)
        self.next_command.copy_(torch.where((env.steps[:, None] % 501) == 0, self.draw(env), self.command))
        cmd = self.command * self.command.new_tensor((2.0, 2.0, 0.25))
        frame = torch.cat(
            (
                0.25 * data.root_link_ang_vel_b[:, 2:],
                data.body_link_mat_w[:, 0, :, 2],
                cmd,
                mdp.joint_pos(env),
                env.last_action,
            ),
            dim=1,
        ).clamp(-100.0, 100.0)
        frame = frame + self.noise * (2 * torch.rand_like(frame) - 1)
        self.frames.copy_(torch.cat((frame[:, None], self.frames[:, :14]), dim=1))
        contact = env.sim.contact("feet").data.found > 0
        touchdown = (self.air_time > 0) & (contact | self.contact)
        self.air_time.add_(env.dt)
        self.landing_reward.copy_(((self.air_time - 0.1) * touchdown).sum(1))
        self.air_time.masked_fill_(contact, 0.0)
        self.contact.copy_(contact)

    def observe(self, _env: Env) -> torch.Tensor:
        """The last 15 readings, newest first."""
        return self.frames.flatten(1)


def target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Apply a short sinusoidal trunk force when due and offset the standing joint targets."""
    command, body = env.component(Command), env.sim.entity("robot")
    age = env.steps[:, None].remainder(command.wait)
    start = (age == 0) & (env.steps[:, None] > 0)
    angle = torch.rand_like(age) * (2 * math.pi)
    direction = torch.cat((angle.cos(), angle.sin()), dim=1)
    command.direction.copy_(torch.where(start, direction, command.direction))
    time = command.duration * env.dt
    torso_mass = float(env.sim.mjm.body_subtreemass[body.root_body])
    scale = 0.5 * torso_mass * command.kick_speed / time
    pulse = scale * (math.pi * age / command.duration).sin()
    kicking = (age < command.duration) & (env.steps[:, None] >= command.wait)
    env.sim.data.torch.xfrc_applied[:, body.root_body, :2].copy_(torch.where(kicking, pulse * command.direction, 0.0))
    return (body.data.default_joint_pos + 0.3 * action).clamp(*command.bounds)


def fallen(env: Env) -> torch.Tensor:
    """End an episode when the torso drops below 18 cm, flips, or a joint leaves the control range."""
    robot = env.sim.entity("robot").data
    low, high = env.component(Command).bounds
    outside = ((robot.joint_pos < low) | (robot.joint_pos > high)).any(1)
    return mdp.tilted(env, 0.0) | (robot.root_link_pos_w[:, 2] < 0.18) | outside


def track_velocity(env: Env) -> torch.Tensor:
    """Reward command tracking and foot swings while penalizing unstable or abrupt movement."""
    tracker = env.component(Command)
    command = tracker.command
    data = env.sim.entity("robot").data
    v_w, w_w = data.root_link_vel_w.split(3, dim=1)
    xy_error = (command[:, :2] - data.root_link_lin_vel_b[:, :2]).square().sum(1)
    yaw_error = (command[:, 2] - data.root_link_ang_vel_b[:, 2]).square()
    lateral = command[:, 1] / command[:, :2].norm(dim=1).clamp_min(1e-6)
    pose = mdp.joint_pos(env).abs().sum(1) * (lateral < 0.1)
    air = tracker.landing_reward * (command[:, :2].norm(dim=1) > 0.05)
    costs = (
        2.0 * v_w[:, 2].square()
        + 0.05 * w_w[:, :2].square().sum(1)
        + 5.0 * data.projected_gravity_b[:, :2].square().sum(1)
        + 0.0002 * data.qfrc_actuator.square().sum(1)
        + 0.1 * (env.action - env.last_action).square().sum(1)
        + 0.5 * pose
        + (fallen(env) & (env.steps <= 500))
    )
    return 1.5 * torch.exp(-4 * xy_error) + 0.8 * torch.exp(-4 * yaw_error) + 0.2 * air - costs


POLICY = [Observation(Command.observe, pure=True)]
BARKOUR_VELOCITY = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(target, device="robot"),
    observations={"policy": POLICY, "critic": POLICY},
    rewards={"track_velocity": Reward(track_velocity, weight=1.0)},
    terminations={"fallen": Termination(fallen), "timeout": Termination.after_steps(1000)},
    components={"command": Command},
    resets={"sim": Reset(mdp.reset_sim), "command": Reset(Command.sample)},
    reward_clip=(0.0, 1e4),
    skip_empty_reset=True,
)

__all__ = ["BARKOUR_VELOCITY"]
