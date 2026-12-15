"""The Unitree Go1 tracks commanded planar velocity on flat or uneven ground."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Termination
from robokit.sim import SimDriver
from robokit.tasks.locomotion.go1_handstand import build_scene


class Twist(Component):
    """Keep a piecewise-constant joystick command and measure each foot's swing."""

    def __init__(self, env: Env):
        n, device = env.num_envs, env.device
        self.feet = torch.tensor(env.sim.entity("robot").find_sites(["FR", "FL", "RR", "RL"]), device=device)
        self.command = torch.zeros(n, 3, device=device)
        self.next_command = torch.zeros_like(self.command)
        self.amplitude = torch.tensor((1.5, 0.8, 1.2), device=device)
        self.nonzero = torch.tensor((0.9, 0.25, 0.5), device=device)
        self.remaining = torch.zeros(n, 1, device=device)
        self.contact = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.last_contact = torch.zeros_like(self.contact)
        self.landed = torch.zeros_like(self.contact)
        self.air = torch.zeros(n, 4, device=device)
        self.air_before_landing = torch.zeros_like(self.air)
        self.peak = torch.zeros_like(self.air)
        self.peak_before_landing = torch.zeros_like(self.air)
        self.previous_action = torch.zeros_like(env.action)
        self.action_change = torch.zeros(n, device=device)
        self.pose_weights = torch.tensor((1.0, 1.0, 0.1) * 4, device=device)

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset selected worlds' gait history and draw their initial twist and interval."""
        select = mask[:, None]
        sample = self.amplitude * (2 * torch.rand_like(self.command) - 1)
        self.command.copy_(torch.where(select, sample, self.command))
        self.next_command.copy_(torch.where(select, sample, self.next_command))
        interval = (-5 * torch.rand_like(self.remaining).clamp_min(1e-6).log() / env.dt).round()
        self.remaining.copy_(torch.where(select, interval, self.remaining))
        for field in (self.contact, self.last_contact, self.landed):
            field.masked_fill_(select, False)
        for field in (self.air, self.air_before_landing, self.peak, self.peak_before_landing, self.previous_action):
            field.masked_fill_(select, 0.0)
        self.action_change.masked_fill_(mask, 0.0)

    def step(self, env: Env):
        self.command.copy_(self.next_command)
        self.remaining.sub_(1)
        refresh = self.remaining <= 0
        sample = torch.rand(env.num_envs, 3, 3, device=env.device)
        new = self.amplitude * (2 * sample[:, 0] - 1) * (sample[:, 1] < self.nonzero)
        self.next_command.copy_(torch.where(refresh & (sample[:, 2] < 0.5), new, self.command))
        interval = (-5 * torch.rand_like(self.remaining).clamp_min(1e-6).log() / env.dt).round()
        self.remaining.copy_(torch.where(refresh, interval, self.remaining))
        self.last_contact.copy_(self.contact)
        self.contact.copy_(env.sim.contact("foot_contact").data.found > 0)
        self.landed.copy_((self.air > 0) & (self.contact | self.last_contact))
        self.air_before_landing.copy_(self.air + env.dt)
        self.air.copy_(torch.where(self.contact, 0.0, self.air_before_landing))
        heights = env.sim.entity("robot").data.site_pos_w[:, self.feet, 2]
        self.peak_before_landing.copy_(torch.maximum(self.peak, heights))
        self.peak.copy_(torch.where(self.contact, 0.0, self.peak_before_landing))
        delta = env.action - env.last_action
        accel = delta - env.last_action + self.previous_action
        self.action_change.copy_(delta.square().sum(1) + accel.square().sum(1))
        self.previous_action.copy_(env.last_action)

    def observe(self, env: Env) -> torch.Tensor:
        """Read the current joystick command."""
        return self.command


def targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Offset the Go1's standing joint angles by 0.5 rad per unit of action."""
    return env.sim.entity("robot").data.default_joint_pos + 0.5 * action


def critic(env: Env) -> torch.Tensor:
    """Clean proprioception, foot contacts and the noisy-policy features' physical measurements."""
    twist = env.component(Twist)
    robot = env.sim.entity("robot").data
    omega = robot.root_link_ang_vel_b
    v_b = mdp.base_lin_vel(env, point="robot/imu")
    q = robot.joint_pos - robot.default_joint_pos
    gravity = robot.projected_gravity_b
    feet_vel = robot.site_lin_vel_w[:, twist.feet].flatten(1)
    return torch.cat(
        (
            v_b,
            omega,
            gravity,
            q,
            robot.joint_vel,
            env.last_action,
            twist.command,
            omega,
            env.sim.get_sensor("accelerometer"),
            gravity,
            v_b,
            robot.root_link_vel_w[:, 3:],
            q,
            robot.joint_vel,
            robot.qfrc_actuator,
            twist.last_contact.float(),
            feet_vel,
            twist.air_before_landing,
            torch.zeros_like(omega),
            torch.zeros_like(omega[:, :1]),
        ),
        dim=1,
    )


def track(env: Env) -> torch.Tensor:
    """Score velocity tracking, steady posture, and clean foot swings."""
    twist = env.component(Twist)
    robot = env.sim.entity("robot").data
    command = twist.command
    moving = command.norm(dim=1) > 0.01
    lin = (mdp.base_lin_vel(env, point="robot/imu")[:, :2] - command[:, :2]).square().sum(1)
    yaw = (robot.root_link_ang_vel_b[:, 2] - command[:, 2]).square()
    pose = robot.joint_pos - robot.default_joint_pos
    feet = robot.site_pos_w[:, twist.feet, 2]
    feet_speed = robot.site_lin_vel_w[:, twist.feet, :2].norm(dim=2)
    air = ((twist.air_before_landing - 0.1) * twist.landed).sum(1) * moving
    landing = ((twist.peak_before_landing / 0.1 - 1).square() * twist.landed).sum(1) * moving
    torque = robot.qfrc_actuator
    costs = (
        0.5 * robot.root_link_vel_w[:, 2].square()
        + 0.05 * robot.root_link_vel_w[:, 3:5].square().sum(1)
        + 5 * robot.projected_gravity_b[:, :2].square().sum(1)
        + mdp.tilted(env, 0.0)
        + (~moving) * pose.abs().sum(1)
        + 0.0002 * (torque.norm(dim=1) + torque.abs().sum(1))
        + 0.01 * twist.action_change
        + 0.001 * (torque * robot.joint_vel).abs().sum(1)
        + 0.1 * (feet_speed.square() * twist.contact).sum(1) * moving
        + 2 * ((feet - 0.1).abs() * feet_speed.sqrt()).sum(1)
        + 0.2 * landing
        + mdp.joint_pos_limits(env, soft=0.95)
    )
    posture = torch.exp(-(pose.square() * twist.pose_weights).sum(1))
    return torch.exp(-4 * lin) + 0.5 * torch.exp(-4 * yaw) + 0.5 * posture + 0.1 * air - costs


POLICY = [
    Observation(mdp.base_lin_vel, point="robot/imu", noise=0.1, pure=True),
    Observation(mdp.base_ang_vel, noise=0.2, pure=True),
    Observation(mdp.projected_gravity, noise=0.05, pure=True),
    Observation(mdp.joint_pos, noise=0.03, pure=True),
    Observation(mdp.joint_vel, noise=1.5, pure=True),
    Observation(mdp.last_action, previous=True, pure=True),
    Observation(Twist.observe, pure=True),
]
GO1_VELOCITY = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=Build(build_scene, feet_only=True),
    devices={"robot": SimDriver},
    actions=Action(targets, device="robot"),
    observations={"policy": POLICY, "critic": [Observation(critic, pure=True)]},
    rewards={"track_velocity": Reward(track, weight=1.0)},
    terminations={"fell": Termination(mdp.tilted, up=0.0), "timeout": Termination.after_steps(1000)},
    resets={
        "sim": Reset(mdp.reset_sim),
        "base": Reset(mdp.reset_base, xy=0.5, yaw=3.14, velocity=0.5),
        "joints": Reset(mdp.reset_joints, ctrl=True),
        "twist": Reset(Twist.sample),
    },
    components={"twist": Twist},
    reward_clip=(0.0, 1e4),
    skip_empty_reset=True,
)
GO1_VELOCITY_ROUGH = replace(
    GO1_VELOCITY,
    scene=Build(build_scene, feet_only=True, bumps=True),
)

__all__ = ["GO1_VELOCITY", "GO1_VELOCITY_ROUGH"]
