"""Spot follows velocity or gait commands and recovers from falls."""

import math
from dataclasses import replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.locomotion.go1_getup import Pool


def add_spot(
    spec: mujoco.MjSpec, kp: float, damping: float, full_contacts: bool, servo_damping: float = 20.0
) -> Tuple[str, ...]:
    """Add Spot's authored bodies, actuators and foot markers to a radian-mode spec."""
    trunk = spec.worldbody.add_body(name="robot/body")
    trunk.add_freejoint(name="robot/root")
    trunk.add_site(name="robot/imu")
    trunk.mass, trunk.inertia, trunk.explicitinertial = 32.86, (0.132, 0.132, 0.132), True
    trunk.ipos = (0.006, 0.0, 0.001)
    trunk.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.44, 0.121, 0.112),
        rgba=(0.19, 0.2, 0.24, 1),
        contype=2 if full_contacts else 0,
        conaffinity=1 if full_contacts else 0,
    )
    feet = []
    for leg, fore, left in (("fl", 1, 1), ("fr", 1, -1), ("hl", -1, 1), ("hr", -1, -1)):
        hip_pitch_max = 2.24 if leg == "fr" else 2.295
        knee_max = -0.255 if fore == 1 else -0.248
        parts = (
            ("hx", (0.29785 * fore, 0.055 * left, 0), (1, 0, 0), (-0.7854, 0.7854), (0, 0.111 * left, 0), 1.68, 0.039),
            ("hy", (0, 0.1108 * left, 0), (0, 1, 0), (-0.899, hip_pitch_max), (0.025, 0, -0.32), 2.34, 0.029),
            ("kn", (0.025, 0, -0.32), (0, 1, 0), (-2.793, knee_max), (0, 0, -0.3365), 0.35, 0.019),
        )
        body = trunk
        for kind, pos, axis, limits, tip, mass, radius in parts:
            name = f"robot/{leg}_{kind}"
            body = body.add_body(name=f"{name}_link", pos=pos)
            body.add_joint(name=name, axis=axis, range=limits, damping=damping, armature=0.1, frictionloss=0.2)
            center, inertia = (
                {
                    "hx": (-0.005 * fore, 0.013 * left, 0),
                    "hy": (0.005, -0.002 * left, -0.121),
                    "kn": (0.002, 0, -0.18),
                }[kind],
                {
                    "hx": (0.0023, 0.0021, 0.0018),
                    "hy": (0.0276, 0.0274, 0.00285),
                    "kn": (0.004, 0.00405, 0.00015),
                }[kind],
            )
            body.ipos, body.inertia, body.mass, body.explicitinertial = center, inertia, mass, True
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=(radius, 0, 0),
                fromto=(0, 0, 0, *tip),
                mass=mass,
                rgba=(0.90, 0.70, 0.15, 1) if kind == "hy" else (0.19, 0.2, 0.24, 1),
                contype=2 if full_contacts else 0,
                conaffinity=1 if full_contacts else 0,
            )
            servo = spec.add_actuator(name=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=name, ctrlrange=limits)
            servo.set_to_position(kp=kp, kv=servo_damping)
        foot = f"robot/{leg}_foot"
        body.add_site(name=foot, pos=(0, 0, -0.3365))
        body.add_geom(
            name=foot,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=(0, 0, -0.3365),
            size=(0.036, 0, 0),
            mass=0,
            condim=3,
            solimp=(0.9, 0.95, 0.036, 0.5, 2.0),
            rgba=(0.12, 0.13, 0.15, 1),
            contype=0,
            conaffinity=1,
        )
        feet.append(foot)
    return tuple(feet)


def build_scene(kp: float, damping: float, full_contacts: bool = False) -> Scene:
    """Build Spot's documented joint frames using simple masses and foot contacts (sensor "feet")."""
    spec = mjcf_scene.build_scene_spec(timestep=0.004)
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.iterations, spec.option.ls_iterations = 1, 5
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    floor = spec.geom("floor")
    floor.priority, floor.friction = 1, (0.6, 0.005, 0.0001)
    floor.conaffinity = 2
    feet = add_spot(spec, kp, damping, full_contacts)
    geom = mujoco.mjtObj.mjOBJ_GEOM
    for foot in feet:
        leg = foot.removeprefix("robot/").removesuffix("_foot")
        mjcf_scene.build_contact_sensor(spec, f"feet_{leg}_found", (geom, foot), (geom, "floor"), data=("found",))
    spec.add_sensor(
        name="acceleration",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="robot/imu",
    )
    home = (0.0, 1.04, -1.8) * 4
    spec.add_key(name="home", qpos=(0, 0, 0.46, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=30 if full_contacts else 8, njmax=150)


class Stride(Component):
    """Keep velocity commands, foot swing measurements, and joint error history for Spot observations."""

    def __init__(self, env: Env, gait: bool = False):
        self.env, self.gait = env, gait
        n, device = env.num_envs, env.device
        feet = [f"{leg}_foot" for leg in ("fl", "fr", "hl", "hr")]
        self.feet = torch.tensor(env.sim.entity("robot").find_sites(feet), device=device)
        """The feet's sites, as `add_spot` names them."""
        self.command = torch.zeros(n, 3, device=device)
        self.next_command = torch.zeros_like(self.command)
        self.command_limit = torch.tensor((1.0, 0.5 if gait else 0.8, 1.0), device=device)
        self.previous_action = torch.zeros_like(env.action)
        self.action_change = torch.zeros(n, device=device)
        self.history = torch.zeros(n, 3, 12, device=device)
        self.contact = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.previous_contact = torch.zeros_like(self.contact)
        self.air_time = torch.zeros(n, 4, device=device)
        self.air_time_before_landing = torch.zeros_like(self.air_time)
        self.swing_peak = torch.zeros_like(self.air_time)
        self.swing_before_landing = torch.zeros_like(self.air_time)
        self.landed = torch.zeros_like(self.contact)
        self.frequency = torch.zeros(n, 1, device=device)
        self.mode = torch.zeros(n, dtype=torch.int64, device=device)
        self.height = torch.zeros_like(self.frequency)
        self.offset = torch.zeros(n, 4, device=device)
        self.offsets = math.pi * torch.tensor(
            ((0, 1, 1, 0), (0, 0.5, 1, 1.5), (0, 1, 0, 1), (0, 0, 1, 1), (0, 0, 0, 0)), device=device
        )
        self.noise = torch.zeros(n, 30, device=device)
        self.noise_scale = torch.tensor(
            (0.10,) * 3 + (0.03,) * 3 + (0.05,) * 12 + (0.01, 0.005, 0.02) * 4, device=device
        )

    def draw(self, env: Env) -> torch.Tensor:
        """Sample a commanded planar twist and occasionally command no motion."""
        u = torch.rand(env.num_envs, 4, device=env.device)
        return torch.where(u[:, 3:] < 0.1, 0.0, (2 * u[:, :3] - 1) * self.command_limit)

    def sample(self, env: Env, mask: torch.Tensor):
        select = mask[:, None]
        self.command.copy_(torch.where(select, self.draw(env), self.command))
        self.next_command.copy_(torch.where(select, self.command, self.next_command))
        self.noise.copy_(torch.where(select, self.noise_scale * (2 * torch.rand_like(self.noise) - 1), self.noise))
        self.contact.masked_fill_(select, True)
        for field in (self.previous_contact, self.landed):
            field.masked_fill_(select, False)
        for field in (
            self.previous_action,
            self.air_time,
            self.air_time_before_landing,
            self.swing_peak,
            self.swing_before_landing,
        ):
            field.masked_fill_(select, 0.0)
        self.action_change.masked_fill_(mask, 0.0)
        self.history.masked_fill_(select[:, :, None], 0.0)
        initial = env.sim.entity("robot").data.default_joint_pos + self.noise[:, 6:18]
        self.history[:, 0].copy_(torch.where(select, initial, self.history[:, 0]))
        if self.gait:
            sample = torch.rand(env.num_envs, 3, device=env.device)
            self.frequency.copy_(torch.where(select, 0.5 + 3.5 * sample[:, :1], self.frequency))
            self.height.copy_(torch.where(select, 0.08 + 0.32 * sample[:, 1:2], self.height))
            self.mode.copy_(torch.where(mask, (5 * sample[:, 2]).long(), self.mode))
            self.offset.copy_(torch.where(select, self.offsets[self.mode], self.offset))

    def step(self, env: Env):
        data = env.sim.entity("robot").data
        self.command.copy_(self.next_command)
        self.next_command.copy_(torch.where(env.steps[:, None].remainder(201) == 0, self.draw(env), self.command))
        self.noise.copy_(self.noise_scale * (2 * torch.rand_like(self.noise) - 1))
        error = data.joint_pos - data.joint_pos_target + self.noise[:, 6:18]
        self.history.copy_(torch.cat((error[:, None], self.history[:, :2]), dim=1))
        self.previous_contact.copy_(self.contact)
        self.contact.copy_(env.sim.contact("feet").data.found > 0)
        self.swing_before_landing.copy_(torch.maximum(self.swing_peak, data.site_pos_w[:, self.feet, 2]))
        self.swing_peak.copy_(torch.where(self.contact, 0.0, self.swing_before_landing))
        self.landed.copy_((self.air_time > 0) & (self.contact | self.previous_contact))
        self.air_time_before_landing.copy_(self.air_time + env.dt)
        self.air_time.copy_(torch.where(self.contact, 0.0, self.air_time_before_landing))
        delta = env.action - env.last_action
        accel = delta - env.last_action + self.previous_action
        self.action_change.copy_(delta.square().sum(1) + accel.square().sum(1))
        self.previous_action.copy_(env.last_action)

    @property
    def phase(self) -> torch.Tensor:
        """The relative foot phases of the selected quadruped gait."""
        elapsed = (self.env.steps[:, None] - 1).clamp_min(0) * self.env.dt
        return (self.offset + self.frequency * (2 * math.pi * elapsed) + math.pi).remainder(2 * math.pi) - math.pi


def joint_targets(env: Env, action: torch.Tensor, scale: float, relative: bool = False) -> torch.Tensor:
    """Offset the standing or current joint angles and respect their travel limits."""
    data = env.sim.entity("robot").data
    start = data.joint_pos if relative else data.default_joint_pos
    return (start + scale * action).clamp(*data.soft_joint_pos_limits.T)


def observation(env: Env, gait: bool = False, privileged: bool = False) -> torch.Tensor:
    """Read proprioception, pose history, and either commanded gait or velocity."""
    stride = env.component(Stride)
    data = env.sim.entity("robot").data
    gyro = torch.where(env.steps[:, None] > 0, data.root_link_ang_vel_b, 0.0)
    up = data.body_link_mat_w[:, 0, :, 2]
    joints = data.joint_pos if gait else data.joint_pos - data.default_joint_pos
    base = (
        gyro + stride.noise[:, :3],
        up + stride.noise[:, 3:6],
        joints + stride.noise[:, 6:18],
        stride.history.flatten(1),
    )
    if gait:
        phase = stride.phase
        return torch.cat(
            (
                *base,
                stride.contact.float(),
                phase.cos(),
                phase.sin(),
                stride.frequency,
                stride.mode[:, None],
                stride.height,
            ),
            dim=1,
        )
    feet = data.site_pos_w[:, stride.feet] - data.root_link_pos_w[:, None]
    local_feet = torch.einsum("nji,nkj->nki", data.body_link_mat_w[:, 0], feet).flatten(1)
    actor = torch.cat((*base, local_feet + stride.noise[:, 18:], env.last_action, stride.command), dim=1)
    if not privileged:
        return actor
    return torch.cat(
        (
            actor,
            gyro,
            env.sim.get_sensor("acceleration"),
            up,
            data.root_link_lin_vel_b,
            data.root_link_vel_w[:, 3:],
            joints,
            local_feet,
            data.joint_vel,
            data.qfrc_actuator,
            stride.previous_contact.float(),
            data.site_lin_vel_w[:, stride.feet].flatten(1),
            stride.air_time_before_landing,
            torch.zeros_like(gyro),
        ),
        dim=1,
    )


def track(env: Env, gait: bool = False) -> torch.Tensor:
    """Reward velocity tracking with either gait phase matching or contact and energy regularization."""
    stride = env.component(Stride)
    data, command = env.sim.entity("robot").data, stride.command
    xy = (data.root_link_lin_vel_b[:, :2] - command[:, :2]).square().sum(1)
    yaw = (data.root_link_ang_vel_b[:, 2] - command[:, 2]).square()
    joint_error = data.joint_pos - data.default_joint_pos
    z_speed = data.root_link_vel_w[:, 2].square()
    xy_rate = data.root_link_vel_w[:, 3:5].square().sum(1)
    foot_z = data.site_pos_w[:, stride.feet, 2]
    if gait:
        f = 1 - stride.phase.abs() / math.pi
        desired = stride.height * f.square() * (3 - 2 * f)
        phase_score = torch.exp(-10 * (foot_z - desired).square().sum(1))
        costs = z_speed * (stride.mode > 2) + xy_rate + joint_error[:, ::3].square().sum(1)
        return (0.5 * ((-4 * xy).exp() + (-4 * yaw).exp()) + 2 * phase_score) * torch.exp(-0.1 * costs)
    moving = command.norm(dim=1) >= 0.01
    posture = torch.where(moving, 1.0, torch.exp(-10 * joint_error.square().sum(1)))
    torque = data.qfrc_actuator
    speed = data.site_lin_vel_w[:, stride.feet, :2].norm(dim=2)
    airtime = ((stride.air_time_before_landing - 0.1) * stride.landed).sum(1) * moving
    foot_height = ((stride.swing_before_landing / 0.12 - 1).square() * stride.landed).sum(1) * moving
    costs = (
        2 * z_speed
        + 0.05 * xy_rate
        + 5 * data.projected_gravity_b[:, :2].square().sum(1)
        + mdp.tilted(env, 0.85)
        + 0.0002 * (torque.norm(dim=1) + torque.abs().sum(1))
        + 0.01 * stride.action_change
        + 0.001 * (torque * data.joint_vel).abs().sum(1)
        + 0.1 * (speed.square() * stride.contact).sum(1)
        + 2 * ((foot_z - 0.12).abs() * speed.sqrt()).sum(1)
        + 0.1 * foot_height
    )
    return 1.5 * torch.exp(-4 * xy) + 0.8 * torch.exp(-4 * yaw) + posture + 0.1 * airtime - costs


def up(env: Env) -> torch.Tensor:
    """The torso up axis expressed in world coordinates."""
    return env.sim.entity("robot").data.body_link_mat_w[:, 0, :, 2]


def recover(env: Env) -> torch.Tensor:
    """Reward returning to the upright standing pose at 46 cm."""
    tilt = up(env)
    error = tilt[:, :2].square().sum(1) + (tilt[:, 2] - 1).square()
    height = (env.sim.entity("robot").data.root_link_pos_w[:, 2] / 0.46).clamp(0.0, 1.0)
    stand = error < 0.01
    posture = torch.exp(-0.5 * mdp.joint_pos(env).square().sum(1))
    hold = torch.exp(-0.5 * env.action.square().sum(1))
    return torch.exp(-2 * error) + height + stand * (posture + (height > 0.995) * hold)


SPOT_VELOCITY = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=Build(build_scene, kp=300, damping=1),
    devices={"robot": SimDriver},
    actions=Action(joint_targets, device="robot", scale=0.3),
    observations={
        "policy": [Observation(observation, pure=True)],
        "critic": [Observation(observation, pure=True, privileged=True)],
    },
    rewards={"track_velocity": Reward(track, weight=1.0)},
    terminations={"fell": Termination(mdp.tilted, up=0.85), "timeout": Termination.after_steps(1000)},
    components={"stride": Stride},
    resets={"sim": Reset(mdp.reset_sim), "stride": Reset(Stride.sample)},
    reward_clip=(0.0, 1e4),
    skip_empty_reset=True,
)
SPOT_GAIT = replace(
    SPOT_VELOCITY,
    scene=Build(build_scene, kp=400, damping=10),
    actions=Action(joint_targets, device="robot", scale=0.6),
    observations={key: [Observation(observation, pure=True, gait=True)] for key in ("policy", "critic")},
    rewards={"track_gait": Reward(track, weight=1.0, gait=True)},
    components={"stride": Use(Stride, gait=True)},
)
SPOT_GETUP = replace(
    SPOT_VELOCITY,
    num_envs=4096,
    scene=Build(build_scene, kp=400, damping=20, full_contacts=True),
    actions=Action(joint_targets, device="robot", scale=0.6, relative=True),
    observations={
        key: [
            Observation(mdp.base_ang_vel, noise=0.2),
            Observation(up, noise=0.05),
            Observation(mdp.joint_pos, noise=0.01),
            Observation(mdp.last_action, previous=True),
        ]
        for key in ("policy", "critic")
    },
    rewards={"recover": Reward(recover, weight=1.0)},
    terminations={"limits": Termination(mdp.joint_pos_limits), "timeout": Termination.after_steps(300)},
    components={"pool": Use(Pool, height=1.0, root_velocity=0.0)},
    resets={"pool": Reset(Pool.draw)},
)

__all__ = ["SPOT_GAIT", "SPOT_GETUP", "SPOT_VELOCITY"]
