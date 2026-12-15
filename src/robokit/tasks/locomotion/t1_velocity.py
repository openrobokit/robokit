"""Booster T1 tracks planar velocity commands on flat ground and low bumps."""

import math
from dataclasses import replace
from typing import Optional, Sequence

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import booster_t1
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene


MOTORS = {  # position gain, peak torque (Nm), and joint travel (rad) for the 23-actuator body
    "aahead_yaw": (20, 7, -1.57, 1.57),
    "aahead_pitch": (20, 7, -0.35, 1.22),
    "shoulder_pitch": (20, 18, -3.31, 1.22),
    "shoulder_roll": (20, 18, -1.74, 1.57),
    "elbow_pitch": (20, 18, -2.27, 2.27),
    "elbow_yaw": (20, 18, -2.44, 0),
    "waist_yaw": (50, 30, -1.57, 1.57),
    "hip_pitch": (30, 45, -1.8, 1.57),
    "hip_roll": (30, 30, -0.2, 1.57),
    "hip_yaw": (30, 30, -1, 1),
    "knee_pitch": (30, 60, 0, 2.34),
    "ankle_pitch": (10, 20, -0.87, 0.35),
    "ankle_roll": (10, 15, -0.44, 0.44),
}

HOME = {  # the standing pose's joints (rad), the rest at 0
    "left_shoulder_roll": -1.4, "right_shoulder_roll": 1.4, "left_elbow_yaw": -0.4, "right_elbow_yaw": 0.4,
    "left_hip_pitch": -0.2, "right_hip_pitch": -0.2, "left_knee_pitch": 0.4, "right_knee_pitch": 0.4,
    "left_ankle_pitch": -0.2, "right_ankle_pitch": -0.2,
}  # fmt: skip


def build_scene(bumps: bool = False) -> Scene:
    """Build the T1 with position servos, four sole contacts per foot (sensor "feet"), and a trunk IMU."""
    robot = mjcf_scene.build_robot_spec(booster_t1.URDF_PATH, prefix="robot/")
    trunk = robot.body("robot/trunk")
    trunk.add_freejoint(name="robot/root")
    trunk.add_site(name="robot/imu")
    for side in ("left", "right"):
        robot.delete(robot.body(f"robot/{side}_wrist_pitch_link"))
        hand = robot.body(f"robot/{side}_elbow_yaw_link")
        hand.inertia *= 0.33 / hand.mass
        hand.mass = 0.33
    for geom in robot.geoms:
        geom.contype = geom.conaffinity = 0
        geom.mass = 0.0
    for joint in robot.joints:
        if joint.name == "robot/root":
            continue
        name = joint.name.split("/")[-1].replace("_joint", "")
        role = name.replace("left_", "").replace("right_", "")
        gain, force, lo, hi = MOTORS[role]
        if name.startswith("right_") and role in ("shoulder_roll", "elbow_yaw", "hip_roll"):
            lo, hi = -hi, -lo
        joint.range = (lo, hi)
        joint.actfrcrange = (-force, force)
        joint.damping[0] = 2.0 if gain == 20.0 else 3.0
        joint.frictionloss = 0.1
        joint.armature = 0.005
        actuator = robot.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=gain)
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.ctrlrange = joint.range

    for side in ("left", "right"):
        ankle = robot.body(f"robot/{side}_ankle_roll_link")
        ankle.add_site(name=f"robot/{side}_foot")
        ankle.add_geom(
            name=f"robot/{side}_sole",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(0.01, 0, -0.015),
            size=(0.1115, 0.05, 0.015),
            mass=0,
            contype=4,
            conaffinity=4,
        )
        for i, (x, y) in enumerate(((0.1015, 0.04), (0.1015, -0.04), (-0.1015, 0.04), (-0.1015, -0.04))):
            ankle.add_geom(
                name=f"robot/{side}_corner_{i}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=(x, y, -0.02),
                size=(0.01, 0, 0),
                mass=0,
                contype=2,
                conaffinity=1,
                condim=1,
            )

    spec = mjcf_scene.build_scene_spec([(robot, (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))], floor=False, timestep=0.002)
    if bumps:
        heights = np.random.default_rng(0).random((101, 101))
        heights = (2.0 * heights + np.roll(heights, 1, axis=0) + np.roll(heights, 1, axis=1)) / 4.0
        spec.add_hfield(name="bumps", size=(10, 10, 0.05, 1), nrow=101, ncol=101, userdata=heights.ravel().tolist())
        floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="bumps")
    else:
        floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    floor.contype, floor.conaffinity, floor.priority, floor.condim = 1, 2, 1, 3
    floor.friction = (0.6, 0.005, 0.0001)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    spec.option.iterations, spec.option.ls_iterations, spec.option.ccd_iterations = 3, 5, 10
    positions = [
        HOME.get(j.name.split("/")[-1].replace("_joint", ""), 0.0) for j in spec.joints if j.name != "robot/root"
    ]
    z = 0.72 if bumps else 0.665
    spec.add_key(name="home", qpos=(0, 0, z, 1, 0, 0, 0, *positions), ctrl=positions)
    geom_type = mujoco.mjtObj.mjOBJ_GEOM
    for side in ("left", "right"):
        for i in range(4):
            foot = (geom_type, f"robot/{side}_corner_{i}")
            mjcf_scene.build_contact_sensor(spec, f"feet_{side}_{i}_found", foot, (geom_type, "floor"), data=("found",))
    mjcf_scene.build_contact_sensor(
        spec, "feet_collision", (geom_type, "robot/left_sole"), (geom_type, "robot/right_sole"), data=("found",)
    )
    spec.add_sensor(
        name="acceleration",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="robot/imu",
    )
    return Scene(
        spec, torch_stream=True, key="home", nconmax=12, njmax=96
    )  # entity "robot", its soft joint limits 95% of each range


class Walk(Component):
    """Track sampled velocity commands, gait phase, contact ages, and noisy actor readings; `feet`: the feet's sites."""

    def __init__(
        self,
        env: Env,
        lateral_limit: float = 0.8,
        frequency_high: float = 1.75,
        angle_noise: Optional[Sequence[float]] = None,
        contacts_per_foot: int = 4,
        feet: Sequence[str] = ("left_foot", "right_foot"),
    ):
        n, device = env.num_envs, env.device
        self.feet = torch.tensor(env.sim.entity("robot").find_sites(feet), device=device)
        self.limit = torch.tensor((1.0, lateral_limit, 1.0), device=device)
        self.frequency_range = frequency_high - 1.25
        self.contacts_per_foot = contacts_per_foot
        self.command = torch.zeros(n, 3, device=device)
        self.next_command = torch.zeros_like(self.command)
        self.period = torch.zeros(n, 1, device=device)
        self.phase = torch.zeros(n, 2, device=device)
        self.next_phase = torch.zeros_like(self.phase)
        self.standing_phase = torch.tensor((0.0, math.pi), device=device)
        self.contact = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.landed = torch.zeros_like(self.contact)
        self.air_time = torch.zeros(n, 2, device=device)
        self.air_time_before_landing = torch.zeros_like(self.air_time)
        n_joints = len(env.action_names)
        joint_noise = [0.03] * n_joints if angle_noise is None else list(angle_noise)
        noise = [0.1] * 3 + [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + joint_noise + [1.5] * n_joints
        self.noise = torch.zeros(n, 12 + 3 * n_joints + 4, device=device)
        self.noise_scale = torch.tensor(noise + [0.0] * (n_joints + 4), device=device)
        self.push_steps = torch.ones(n, 1, device=device)
        names = env.sim.entity("robot").joint_names
        self.pose_weights = torch.tensor(
            [
                0.1 if "shoulder_pitch" in name else 0.01 if "hip_pitch" in name or "knee" in name else 1.0
                for name in names
            ],
            device=device,
        )
        self.hip = torch.tensor(
            [i for i, name in enumerate(names) if "hip_roll" in name or "hip_yaw" in name], device=device
        )
        self.knee = torch.tensor([i for i, name in enumerate(names) if "knee" in name], device=device)

    def draw(self, env: Env) -> torch.Tensor:
        """Draw horizontal velocity and yaw rate, including standing commands."""
        rand = torch.rand(env.num_envs, 4, device=env.device)
        return torch.where(rand[:, 3:] < 0.1, 0.0, (2 * rand[:, :3] - 1) * self.limit)

    def sample(self, env: Env, mask: torch.Tensor):
        select = mask[:, None]
        draw = torch.rand(env.num_envs, 2, device=env.device)
        self.period.copy_(
            torch.where(select, 2 * math.pi * env.dt * (1.25 + self.frequency_range * draw[:, :1]), self.period)
        )
        self.push_steps.copy_(torch.where(select, ((5 + 5 * draw[:, 1:]) / env.dt).round(), self.push_steps))
        self.phase.copy_(torch.where(select, self.standing_phase, self.phase))
        self.next_phase.copy_(torch.where(select, self.standing_phase, self.next_phase))
        self.command.copy_(torch.where(select, self.draw(env), self.command))
        self.next_command.copy_(torch.where(select, self.command, self.next_command))
        self.noise.copy_(torch.where(select, (2 * torch.rand_like(self.noise) - 1) * self.noise_scale, self.noise))
        self.contact.masked_fill_(select, False)
        self.landed.masked_fill_(select, False)
        self.air_time.masked_fill_(select, 0.0)
        self.air_time_before_landing.masked_fill_(select, 0.0)

    def step(self, env: Env):
        self.phase.copy_(self.next_phase)
        self.command.copy_(self.next_command)
        moving = self.command.norm(dim=1, keepdim=True) > 0.01
        next_phase = (self.phase + self.period + math.pi).remainder(2 * math.pi) - math.pi
        self.next_phase.copy_(torch.where(moving, next_phase, math.pi))
        self.next_command.copy_(torch.where(env.steps[:, None] % 501 == 0, self.draw(env), self.command))
        self.noise.copy_((2 * torch.rand_like(self.noise) - 1) * self.noise_scale)
        feet = env.sim.contact("feet").data.found[:, : 2 * self.contacts_per_foot].reshape(env.num_envs, 2, -1).any(2)
        self.landed.copy_((self.air_time > 0) & (feet | self.contact))
        self.air_time_before_landing.copy_(self.air_time + env.dt)
        self.air_time.copy_(torch.where(feet, 0.0, self.air_time_before_landing))
        self.contact.copy_(feet)


def targets(env: Env, action: torch.Tensor, scale: float = 1.0, push_max: float = 1.0) -> torch.Tensor:
    """Offset the home angles and apply a horizontal velocity disturbance at sampled intervals."""
    walk = env.component(Walk)
    sample = torch.rand(env.num_envs, 2, device=env.device)
    angle = sample[:, :1] * (2 * math.pi)
    push = torch.cat((angle.cos(), angle.sin()), dim=1) * (0.1 + (push_max - 0.1) * sample[:, 1:])
    due = (env.steps[:, None] + 1).remainder(walk.push_steps) == 0
    env.sim.data.torch.qvel[:, :2].add_(torch.where(due, push, 0.0))
    return env.sim.entity("robot").data.default_joint_pos + scale * action


def reset_joints(env: Env, mask: torch.Tensor):
    """Scale the home angles independently and start the servos at the resulting pose."""
    robot = env.sim.entity("robot")
    q = robot.data.default_joint_pos * (0.5 + torch.rand_like(env.action))
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    ctrl = env.sim.data.torch.ctrl
    ctrl.copy_(torch.where(mask[:, None], q, ctrl))


def actor(env: Env) -> torch.Tensor:
    """Noisy proprioception and the commanded body velocity and gait."""
    data = env.sim.entity("robot").data
    walk = env.component(Walk)
    gravity = data.projected_gravity_b
    pose = data.joint_pos - data.default_joint_pos
    return (
        torch.cat(
            (
                data.root_link_lin_vel_b,
                data.root_link_ang_vel_b,
                gravity,
                walk.command,
                pose,
                data.joint_vel,
                env.last_action,
                walk.phase.cos(),
                walk.phase.sin(),
            ),
            dim=1,
        )
        + walk.noise
    )


def critic(env: Env) -> torch.Tensor:
    """The policy input and clean trunk, joint and contact measurements."""
    data = env.sim.entity("robot").data
    walk = env.component(Walk)
    gravity = data.projected_gravity_b
    feet_v = data.site_lin_vel_w[:, walk.feet].flatten(1)
    return torch.cat(
        (
            actor(env),
            data.root_link_ang_vel_b,
            env.sim.get_sensor("acceleration"),
            gravity,
            data.root_link_lin_vel_b,
            data.root_link_vel_w[:, 3:],
            data.joint_pos - data.default_joint_pos,
            data.joint_vel,
            data.root_link_pos_w[:, 2:],
            data.qfrc_actuator,
            walk.contact.float(),
            feet_v,
            walk.air_time_before_landing,
        ),
        dim=1,
    )


def walk_score(env: Env) -> torch.Tensor:
    """Track the command and foot lifts while limiting tilt, slipping and stance errors."""
    walk = env.component(Walk)
    data = env.sim.entity("robot").data
    v_b, w_b = data.root_link_lin_vel_b, data.root_link_ang_vel_b
    rotation = data.body_link_mat_w[:, 0]
    up = rotation[:, :, 2]
    feet_xyz = data.site_pos_w[:, walk.feet]
    swing = 1 - walk.phase.abs() / math.pi
    desired_z = 0.12 * swing.square() * (3 - 2 * swing)
    xy_tracking = torch.exp(-4 * (walk.command[:, :2] - v_b[:, :2]).square().sum(1))
    yaw_tracking = torch.exp(-4 * (walk.command[:, 2] - w_b[:, 2]).square())
    phase_tracking = torch.exp(-100 * (feet_xyz[:, :, 2] - desired_z).square().sum(1))
    air_time = ((walk.air_time_before_landing - 0.2) * walk.landed).clamp(max=0.3).sum(1)
    air_time = air_time * (walk.command.norm(dim=1) > 0.1)
    pose = (data.joint_pos - data.default_joint_pos).abs()
    pose_cost = (pose.square() * walk.pose_weights).sum(1)
    joint_cost = pose[:, walk.knee].sum(1) + pose[:, walk.hip].sum(1) * (walk.command[:, 1].abs() > 0.1)
    slip = data.root_link_vel_w[:, :2].norm(dim=1) * walk.contact.sum(1)
    heading = rotation[:, :2, 0]
    lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
    span = (((feet_xyz[:, 0, :2] - feet_xyz[:, 1, :2]) * lateral).sum(1) / heading.norm(dim=1).clamp_min(1e-6)).abs()
    crossing = (0.2 - span).clamp(0.0, 0.1) + (env.sim.get_sensor("feet_collision")[:, 0] > 0)
    costs = (
        0.15 * w_b[:, :2].square().sum(1)
        + up[:, :2].square().sum(1)
        + 0.25 * slip
        + 0.1 * joint_cost
        + pose_cost
        + crossing
        + mdp.joint_pos_limits(env, soft=0.95)
    )
    return xy_tracking + 0.5 * yaw_tracking + phase_tracking + 2 * air_time + 0.25 - costs


T1_VELOCITY = EnvConfig(
    num_envs=8192,
    dt=0.02,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(targets, device="robot"),
    observations={"policy": [Observation(actor, pure=True)], "critic": [Observation(critic, pure=True)]},
    rewards={"walk": Reward(walk_score, weight=1.0)},
    terminations={
        "fallen": Termination(mdp.tilted, up=0.0),
        "diverged": Termination(mdp.diverged),
        "timeout": Termination.after_steps(1000),
    },
    components={"walk": Walk},
    resets={
        "sim": Reset(mdp.reset_sim),
        "base": Reset(mdp.reset_base, xy=0.5, yaw=3.14, velocity=0.5),
        "joints": Reset(reset_joints),
        "walk": Reset(Walk.sample),
    },
    reward_clip=(0.0, 1e4),
    skip_empty_reset=True,
)
T1_VELOCITY_ROUGH = replace(T1_VELOCITY, scene=Build(build_scene, bumps=True))

__all__ = ["T1_VELOCITY", "T1_VELOCITY_ROUGH"]
