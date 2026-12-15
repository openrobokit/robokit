"""Walking or hopping in place at a sampled rhythm with the Unitree H1."""

import math

import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Termination
from robokit.sim import SimDriver
from robokit.tasks.locomotion.h1_gait import build_scene


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Offset the home joint angles by 0.6 rad per unit of action."""
    robot = env.sim.entity("robot").data
    return (robot.default_joint_pos + 0.6 * action).clamp(*robot.soft_joint_pos_limits.T)


class Gait(Component):
    """Sample a rhythm per episode and track the last three joint readings and target errors; the feet and IMU."""

    def __init__(self, env: Env):
        n, device = env.num_envs, env.device
        self.env = env
        self.robot = robot = env.sim.entity("robot")
        self.foot_sites = torch.tensor(robot.find_sites(["left_foot", "right_foot"]), device=device)
        self.imu_body = robot.find_bodies(["imu_link"])[0]  # on the torso; the IMU site's frame is its
        self.imu_site = robot.find_sites(["imu"])[0]
        self.frequency = torch.zeros(n, 1, device=device)
        self.hop = torch.zeros_like(self.frequency)
        self.height = torch.zeros_like(self.frequency)
        self.history = torch.zeros(n, 2, 3, len(env.action_names), device=device)
        self.home_contact = env.sim.contact("foot_contact").data.found.reshape(n, 2, -1).any(2)
        names = robot.joint_names
        weights = []
        for name in names:
            if "hip_pitch" in name or "knee" in name:
                weights.append(0.0)
            elif "torso" in name:
                weights.append(2.0)
            else:
                weights.append(5.0 if "hip" in name or "ankle" in name else 1.0)
        self.pose_weights = torch.tensor(weights, device=device)

    def sample(self, env: Env, mask: torch.Tensor):
        mask = mask[:, None]
        sample = torch.rand(env.num_envs, 3, device=env.device)
        self.frequency.copy_(torch.where(mask, 0.5 + 3.5 * sample[:, :1], self.frequency))
        self.hop.copy_(torch.where(mask, (sample[:, 1:2] < 0.5).float(), self.hop))
        self.height.copy_(torch.where(mask, 0.08 + 0.32 * sample[:, 2:], self.height))
        self.history.masked_fill_(mask[:, :, None, None], 0.0)
        home = self.robot.data.default_joint_pos
        self.history[:, 1, 0].copy_(torch.where(mask, home, self.history[:, 1, 0]))

    def step(self, env: Env):
        robot = self.robot.data
        latest = torch.stack((robot.joint_vel, robot.joint_pos - robot.joint_pos_target), dim=1)
        self.history.copy_(torch.cat((latest[:, :, None], self.history[:, :, :2]), dim=2))

    @property
    def phase(self) -> torch.Tensor:
        """The two feet's phases in radians, separated by half a cycle during walking."""
        elapsed = (self.env.steps[:, None] - 1).clamp_min(0) * self.env.dt
        left = 2 * math.pi * self.frequency * elapsed
        right = left + math.pi * (1 - self.hop)
        return (torch.cat((left, right), 1) + math.pi).remainder(2 * math.pi) - math.pi

    def gyro(self, _env: Env) -> torch.Tensor:
        """The torso's angular velocity in the IMU frame."""
        robot, imu = self.robot.data, self.imu_body
        rotation = robot.body_link_mat_w[:, imu]
        rate = robot.body_link_ang_vel_w[:, imu]
        gyro = torch.einsum("nji,nj->ni", rotation, rate)
        return torch.where(self.env.steps[:, None] == 0, 0.0, gyro)

    def up(self, _env: Env) -> torch.Tensor:
        """The IMU's up direction in the world frame."""
        robot, imu = self.robot.data, self.imu_body
        return robot.body_link_mat_w[:, imu, :, 2]

    def history_and_clock(self, _env: Env) -> torch.Tensor:
        """Joint history, contacts and the commanded gait."""
        env, phase = self.env, self.phase
        contact = env.sim.contact("foot_contact").data.found.reshape(env.num_envs, 2, -1).any(2)
        contact = torch.where(env.steps[:, None] == 0, self.home_contact, contact).float()
        return torch.cat(
            (self.history.flatten(1), contact, phase.cos(), phase.sin(), self.frequency, self.hop, self.height), dim=1
        )


def track_height(env: Env) -> torch.Tensor:
    """Reward smooth foot lifts and discourage trunk drift and changes in the standing posture."""
    gait = env.component(Gait)
    fraction = 1 - gait.phase.abs() / math.pi
    desired_height = gait.height * fraction.square() * (3 - 2 * fraction)
    robot = gait.robot.data
    height = robot.site_pos_w[:, gait.foot_sites, 2]
    swing_error = (height - desired_height).square().sum(1)
    pose_error = ((robot.joint_pos - robot.default_joint_pos).square() * gait.pose_weights).sum(1)
    lin_speed = robot.site_lin_vel_w[:, gait.imu_site, :2].square().sum(1)
    ang_speed = robot.body_link_ang_vel_w[:, gait.imu_body].square().sum(1)
    return 2 * torch.exp(-10 * swing_error - 0.1 * (pose_error + lin_speed + ang_speed))


POLICY = [
    Observation(Gait.gyro, noise=0.2, pure=True),
    Observation(Gait.up, noise=0.05, pure=True),
    Observation(mdp.joint_pos, noise=0.01, pure=True),
    Observation(mdp.joint_vel, noise=1.5, pure=True),
    Observation(mdp.last_action, previous=True, pure=True),
    Observation(Gait.history_and_clock, pure=True),
]
H1_INPLACE = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=Build(build_scene, visuals=True),
    devices={"robot": SimDriver},
    actions=Action(joint_targets, device="robot"),
    observations={"policy": POLICY, "critic": POLICY},
    rewards={"track_height": Reward(track_height, weight=1.0)},
    terminations={
        "tilt": Termination(mdp.tilted, up=0.85, body="imu_link"),
        "joint_limits": Termination(mdp.joint_pos_limits),
        "timeout": Termination.after_steps(1000),
    },
    components={"gait": Gait},
    resets={"base": Reset(mdp.reset_base), "joints": Reset(mdp.reset_joints, ctrl=True), "gait": Reset(Gait.sample)},
    skip_empty_reset=True,
)

__all__ = ["H1_INPLACE"]
