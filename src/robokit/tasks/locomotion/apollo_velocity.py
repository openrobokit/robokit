"""Apptronik Apollo tracks a planar velocity command on flat ground."""

import math
from dataclasses import replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Env, Observation, Reset, Reward, Scene, Termination
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion import t1_velocity


def _link(
    spec: mujoco.MjSpec,
    parent: mujoco.MjsBody,
    name: str,
    offset: Tuple[float, float, float],
    axis: Tuple[float, float, float],
    bounds: Tuple[float, float],
    mass: float,
    com: Tuple[float, float, float],
    inertia: Tuple[float, float, float],
    size: Tuple[float, float, float],
    motor: Tuple[float, float, float, float, float],
) -> mujoco.MjsBody:
    name = f"robot/{name}"
    body = parent.add_body(name=f"{name}_link", pos=offset)
    body.mass, body.ipos, body.inertia, body.explicitinertial = mass, com, inertia, True
    kp, kv, torque, armature, friction = motor
    joint = body.add_joint(
        name=name,
        axis=axis,
        range=bounds,
        armature=armature,
        frictionloss=friction,
        actfrcrange=(-torque, torque),
        actfrclimited=mujoco.mjtLimited.mjLIMITED_TRUE,
    )
    servo = spec.add_actuator(
        name=name,
        target=joint.name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        ctrlrange=bounds,
    )
    servo.set_to_position(kp=kp, kv=kv)
    body.add_geom(
        name=f"{name}_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=com,
        size=size,
        contype=0,
        conaffinity=0,
        rgba=(0.78, 0.82, 0.86, 1),
    )
    return body


def build_scene() -> Scene:
    """Build Apollo's 32 joint axes with primitive collision geometry and position drives (sensors "feet", "self")."""
    spec = mjcf_scene.build_scene_spec(timestep=0.005)
    spec.compiler.degree = False
    spec.option.iterations, spec.option.ls_iterations = 3, 5
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    floor = spec.geom("floor")
    floor.priority, floor.friction = 1, (0.6, 0.005, 0.0001)
    root = spec.worldbody.add_body(name="robot/pelvis")
    root.add_freejoint(name="robot/root")
    root.mass, root.ipos, root.inertia, root.explicitinertial = 7.436, (-0.047, 0, -0.072), (0.063, 0.051, 0.028), True
    root.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0, 0, -0.06),
        size=(0.089, 0.142, 0.085),
        contype=0,
        conaffinity=0,
        rgba=(0.24, 0.28, 0.35, 1.0),
    )

    torso = root
    trunk_parts = (
        (
            "torso_yaw",
            (0.03, 0, 0.0312),
            (0, 0, -1),
            (-0.829, 0.829),
            0.824,
            (-0.034, 0, -0.020),
            (0.00123, 0.00076, 0.00159),
            (0.042, 0.042, 0.026),
            (200, 20, 120, 0.2314, 0.7),
        ),
        (
            "torso_roll",
            (0, 0, 0),
            (1, 0, 0),
            (-0.2094, 0.2094),
            0.313,
            (-0.012, 0, 0),
            (0.000345, 0.000092, 0.000415),
            (0.028, 0.043, 0.023),
            (200, 20, 414, 1.565, 4.53),
        ),
        (
            "torso_pitch",
            (0, 0, 0),
            (0, 1, 0),
            (-0.3054, 1.3526),
            19.34,
            (-0.049, 0.0014, 0.1855),
            (0.272, 0.304, 0.220),
            (0.092, 0.156, 0.154),
            (200, 20, 315, 0.971, 13.15),
        ),
    )
    for part in trunk_parts:
        torso = _link(spec, torso, *part)
    torso.add_site(name="robot/imu", pos=(0.037, 0, 0.094))
    neck = torso
    neck_parts = (
        (
            "neck_yaw",
            (-0.0303, 0, 0.3284),
            (0.2588, 0, 0.9659),
            (-1.658, 1.658),
            0.708,
            (0.0065, 0, 0.067),
            (0.00273, 0.00279, 0.00073),
            (0.043, 0.043, 0.068),
            (20, 5, 10.6, 0.0368, 0),
        ),
        (
            "neck_roll",
            (0.0276, 0, 0.1997),
            (0.9659, 0, -0.2588),
            (-0.7854, 0.7854),
            0.019,
            (0, 0, 0),
            (1.0e-6, 1.0e-6, 2.0e-6),
            (0.009, 0.012, 0.009),
            (20, 5, 34.2, 0.00306, 0),
        ),
        (
            "neck_pitch",
            (0, 0, 0),
            (0, 1, 0),
            (-0.2618, 0.5236),
            1.781,
            (0.022, 0, 0.038),
            (0.00708, 0.01360, 0.01084),
            (0.073, 0.065, 0.069),
            (20, 5, 34.2, 0.00256, 0),
        ),
    )
    for part in neck_parts:
        neck = _link(spec, neck, *part)

    for side, s in (("l", 1), ("r", -1)):
        arm = torso
        arm_parts = (
            (
                "shoulder_aa",
                (-0.05, 0.2 * s, 0.32),
                (1, 0, 0),
                (-0.1222, 1.6057) if s == 1 else (-1.6057, 0.1222),
                0.098,
                (0, 0.0025, -0.019),
                (4e-5, 4.6e-5, 1.4e-5),
                (0.029, 0.028, 0.029),
                (50, 5, 78, 0.0983, 2),
            ),
            (
                "shoulder_ie",
                (0, 0, 0),
                (0, 0, 1),
                (-0.4712, 0.4712),
                0.451,
                (-0.008, 0.0155 * s, -0.0232),
                (0.00058, 0.00049, 0.00054),
                (0.044, 0.041, 0.041),
                (50, 5, 67, 0.0823, 1.48),
            ),
            (
                "shoulder_fe",
                (0.0105, 0.0391 * s, 0),
                (0.2588 * s, 0.9659, 0),
                (-2.1817, 0.6109),
                3.51,
                (0.0045, 0, -0.1435),
                (0.0236, 0.0281, 0.00765),
                (0.043, 0.048, 0.155),
                (50, 5, 114, 0.1128, 1.94),
            ),
            (
                "elbow_fe",
                (0.0241, -0.0065 * s, -0.315),
                (0.2588 * s, 0.9659, 0),
                (-2.618, 0.1745),
                0.948,
                (-0.0394, 0.0105 * s, -0.0277),
                (0.00079, 0.00104, 0.00094),
                (0.039, 0.042, 0.053),
                (20, 2, 114, 0.1026, 2.55),
            ),
            (
                "wrist_roll",
                (-0.0386, 0.0104 * s, -0.06),
                (0, 0, 1),
                (-1.6581, 1.6581),
                0.695,
                (0.002, 0.0087 * s, -0.072),
                (0.00294, 0.00282, 0.00076),
                (0.032, 0.029, 0.090),
                (20, 2, 10.6, 0.0368, 0),
            ),
            (
                "wrist_yaw",
                (0.0065, 0.0241 * s, -0.2),
                (0.2588 * s, 0.9659, 0),
                (-0.698, 0.698),
                0.019,
                (0, 0, 0),
                (1e-6, 1e-6, 2e-6),
                (0.010, 0.012, 0.010),
                (20, 2, 34.2, 0.00329, 0),
            ),
            (
                "wrist_pitch",
                (0, 0, 0),
                (0.9659, -0.2588 * s, 0),
                (-0.75, 1.588) if s == 1 else (-1.588, 0.75),
                0.807,
                (0, -0.040 * s, -0.067),
                (0.00460, 0.00485, 0.00240),
                (0.034, 0.050, 0.064),
                (20, 2, 34.2, 0.00288, 0),
            ),
        )
        for name, offset, axis, bounds, mass, com, inertia, size, motor in arm_parts:
            arm = _link(spec, arm, f"{side}_{name}", offset, axis, bounds, mass, com, inertia, size, motor)
    for side, s in (("l", 1), ("r", -1)):
        leg = root
        leg_parts = (
            (
                "hip_ie",
                (-0.02, 0.11 * s, -0.1688),
                (-0.483, -0.2588 * s, 0.8365),
                (-0.5672, 1.0908) if s == 1 else (-1.0908, 0.5672),
                1.50,
                (-0.0367, -0.0067 * s, 0.0085),
                (0.00408, 0.00345, 0.00242),
                (0.058, 0.045, 0.064),
                (200, 20, 120, 0.2314, 7.95),
            ),
            (
                "hip_aa",
                (0, 0, 0),
                (0.866, 0, 0.5),
                (-0.2182, 0.7418) if s == 1 else (-0.7418, 0.2182),
                0.430,
                (-0.0011, 0, 0.0023),
                (0.00034, 0.00013, 0.00035),
                (0.039, 0.038, 0.038),
                (200, 20, 494, 0.3994, 7),
            ),
            (
                "hip_fe",
                (0, 0, 0),
                (0, 1, 0),
                (-1.85, 0.4765),
                10.79,
                (0.0066, 0.0036 * s, -0.2071),
                (0.121, 0.123, 0.0507),
                (0.064, 0.061, 0.208),
                (200, 20, 342, 0.1871, 21.06),
            ),
            (
                "knee_fe",
                (-0.05, 0, -0.425),
                (0, 1, 0),
                (0, 2.618),
                4.575,
                (0.0434, 0.0052 * s, -0.1524),
                (0.06345, 0.06354, 0.01085),
                (0.052, 0.048, 0.208),
                (200, 20, 336, 0.2923, 7.70),
            ),
            (
                "ankle_ie",
                (0.05, 0, -0.425),
                (0.9659, 0, 0.2588),
                (-0.6545, 0.3054) if s == 1 else (-0.3054, 0.6545),
                0.125,
                (0.0094, 0, 0.0034),
                (0.000048, 0.000017, 0.000041),
                (0.022, 0.029, 0.025),
                (50, 5, 120, 0.1219, 0.89),
            ),
            (
                "ankle_pd",
                (0, 0, 0),
                (-0.0449 * s, 0.9848, 0.1677 * s),
                (-1.5708, 0.4363),
                1.181,
                (0.0467, 0.0075 * s, -0.0436),
                (0.00346, 0.00872, 0.00714),
                (0.069, 0.048, 0.032),
                (50, 5, 150, 0.2055, 1.87),
            ),
        )
        for name, offset, axis, bounds, mass, com, inertia, size, motor in leg_parts:
            leg = _link(spec, leg, f"{side}_{name}", offset, axis, bounds, mass, com, inertia, size, motor)
        sole = f"robot/{side}_sole"
        tip = (0.0525, 0.006 * s, -0.0538)
        leg.add_site(name=f"robot/{side}_foot", pos=tip)
        leg.add_geom(
            name=sole,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=tip,
            size=(0.1, 0.0425, 0.009),
            mass=0,
            rgba=(0.20, 0.25, 0.30, 1.0),
            contype=0,
            conaffinity=1,
        )
        geom = mujoco.mjtObj.mjOBJ_GEOM
        mjcf_scene.build_contact_sensor(spec, f"feet_{side}_found", (geom, sole), (geom, "floor"), data=("found",))
    geom = mujoco.mjtObj.mjOBJ_GEOM
    collision_pairs = (
        ("l_sole", "r_sole"),
        ("l_hip_fe_box", "r_hip_fe_box"),
        ("l_knee_fe_box", "r_knee_fe_box"),
        ("l_wrist_pitch_box", "l_hip_fe_box"),
        ("r_wrist_pitch_box", "r_hip_fe_box"),
    )
    for i, (first, second) in enumerate(collision_pairs):
        first, second = f"robot/{first}", f"robot/{second}"
        spec.add_pair(geomname1=first, geomname2=second, condim=1)
        mjcf_scene.build_contact_sensor(spec, f"self_{i}_found", (geom, first), (geom, second), data=("found",))
    arms = (0.2, 0, 0.1, -0.4, 0, 0, 0, -0.2, 0, 0.1, -0.4, 0, 0, 0)
    legs = (0.08, 0.1, -0.477, 1.033, -0.03, -0.537, -0.08, -0.1, -0.477, 1.033, 0.03, -0.537)
    home = (*(0.0,) * 6, *arms, *legs)
    spec.add_key(name="home", qpos=(0, 0, 1.01597, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=16, njmax=96)


class Walk(t1_velocity.Walk):
    """Sample Apollo's gait clock, joystick and occasional velocity disturbances; its torso body and IMU site."""

    def __init__(self, env: Env):
        super().__init__(env, contacts_per_foot=1, feet=("l_foot", "r_foot"))
        robot = env.sim.entity("robot")
        self.torso, self.imu = robot.find_bodies(["torso_pitch_link"])[0], robot.find_sites(["imu"])[0]
        self.limit.copy_(self.limit.new_tensor((1.5, 0.8, 1.5)))
        self.remaining = torch.zeros(env.num_envs, 1, device=env.device)
        self.keep = self.limit.new_tensor((0.9, 0.25, 0.5))
        self.pose_weights = self.limit.new_tensor(
            (5.0,) * 3 + (1.0,) * 3 + (1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0) * 2 + (1.0, 1.0, 0.01, 0.01, 1.0, 1.0) * 2
        )

    def draw(self, env: Env) -> torch.Tensor:
        """Sample a new planar command over Apollo's travel envelope."""
        return (2 * torch.rand_like(self.command) - 1) * self.limit

    def sample(self, env: Env, mask: torch.Tensor):
        super().sample(env, mask)
        interval = (-5 * torch.rand_like(self.remaining).clamp_min(1e-6).log() / env.dt).round()
        self.remaining.copy_(torch.where(mask[:, None], interval, self.remaining))

    def step(self, env: Env):
        super().step(env)
        self.remaining.sub_(1)
        refresh = self.remaining <= 0
        mask = refresh & (torch.rand_like(self.command) < 0.5)
        candidate = self.draw(env) * (torch.rand_like(self.command) < self.keep)
        self.next_command.copy_(torch.where(mask, candidate, self.command))
        wait = (-5 * torch.rand_like(self.remaining).clamp_min(1e-6).log() / env.dt).round()
        self.remaining.copy_(torch.where(refresh, wait, self.remaining))


def observation(env: Env, privileged: bool = False) -> torch.Tensor:
    """Read Apollo's torso IMU, commanded gait, and actuator positions, velocities and history."""
    walk = env.component(Walk)
    robot = env.sim.entity("robot").data
    r = robot.body_link_mat_w[:, walk.torso]
    gyro = torch.einsum("nji,nj->ni", r, robot.body_link_ang_vel_w[:, walk.torso])
    velocity = torch.einsum("nji,nj->ni", r, robot.site_lin_vel_w[:, walk.imu])
    gravity = -r[:, 2]
    q = robot.joint_pos - robot.default_joint_pos
    terms = (
        velocity,
        gyro,
        gravity,
        walk.command,
        q,
        robot.joint_vel,
        env.last_action,
        walk.phase.cos(),
        walk.phase.sin(),
    )
    actor = torch.cat(terms, dim=1) + walk.noise
    if not privileged:
        return actor
    data = env.sim.data.torch
    return torch.cat((actor, gyro, gravity, velocity, q, robot.joint_vel, robot.qfrc_actuator, data.qpos[:, :7]), dim=1)


def track(env: Env) -> torch.Tensor:
    """Track planar velocity and swing height while discouraging torso tilt and self-contact."""
    walk = env.component(Walk)
    data, command = env.sim.entity("robot").data, walk.command
    r = data.body_link_mat_w[:, walk.torso]
    gyro = torch.einsum("nji,nj->ni", r, data.body_link_ang_vel_w[:, walk.torso])
    velocity = torch.einsum("nji,nj->ni", r, data.site_lin_vel_w[:, walk.imu])
    xy = (velocity[:, :2] - command[:, :2]).square().sum(1)
    yaw = (gyro[:, 2] - command[:, 2]).square()
    foot_z = data.site_pos_w[:, walk.feet, 2]
    swing = 1 - walk.phase.abs() / math.pi
    desired = 0.12 * swing.square() * (3 - 2 * swing)
    step_score = torch.exp(-100 * (foot_z - desired).square().sum(1))
    q = (data.joint_pos - data.default_joint_pos).square()
    weight = torch.where(command.norm(dim=1, keepdim=True) < 0.01, 1.0, walk.pose_weights)
    weight[:, (21, 27)] = torch.where(command[:, 1:2].abs() > 0.3, 0.01, 1.0)
    costs = (
        0.15 * gyro[:, :2].square().sum(1)
        + r[:, :2, 2].square().sum(1)
        + (q * weight).sum(1)
        + mdp.contact(env, sensor="self").bool()
    )
    return torch.exp(-4 * xy) + 0.5 * torch.exp(-4 * yaw) + step_score - costs


APOLLO_VELOCITY = replace(
    t1_velocity.T1_VELOCITY,
    scene=build_scene,
    actions=Action(t1_velocity.targets, device="robot", scale=0.5, push_max=2.0),
    observations={
        "policy": [Observation(observation, pure=True)],
        "critic": [Observation(observation, pure=True, privileged=True)],
    },
    rewards={"track_velocity": Reward(track, weight=1.0)},
    terminations={
        **t1_velocity.T1_VELOCITY.terminations,
        "fallen": Termination(mdp.tilted, up=0.0, body="torso_pitch_link"),
    },
    components={"walk": Walk},
    resets={**t1_velocity.T1_VELOCITY.resets, "walk": Reset(Walk.sample)},
    reward_clip=None,
)

__all__ = ["APOLLO_VELOCITY"]
