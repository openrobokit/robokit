"""The original Berkeley Humanoid tracks planar velocity on flat ground or low bumps."""

import math
from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Reward, Scene, Use
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion import t1_velocity


def build_scene(bumps: bool = False) -> Scene:
    """Build the torso and two six-joint legs using geometric primitives and the measured joint axes."""
    spec = mjcf_scene.build_scene_spec(floor=False, timestep=0.002)
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.iterations, spec.option.ls_iterations = 3, 5
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    if bumps:
        h = np.random.default_rng(0).random((101, 101))
        h = (2 * h + np.roll(h, 1, 0) + np.roll(h, 1, 1)) / 4
        spec.add_hfield(name="bumps", size=(10, 10, 0.05, 1), nrow=101, ncol=101, userdata=h.ravel().tolist())
        floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="bumps")
    else:
        floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    floor.friction, floor.priority = (0.6, 0.005, 0.0001), 1
    root = spec.worldbody.add_body(name="robot/torso")
    root.add_freejoint(name="robot/root")
    root.add_site(name="robot/imu")
    root.mass, root.inertia, root.explicitinertial = 5.378, (0.090, 0.082, 0.053), True
    root.ipos = (0.012, -0.002, 0.114)
    root.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.02, 0, 0.12),
        size=(0.090, 0.125, 0.125),
        contype=0,
        conaffinity=0,
        rgba=(0.17, 0.25, 0.37, 1),
    )
    for side, sign, sole in (("LL", 1, "left"), ("LR", -1, "right")):
        s = math.sqrt(0.5)
        joints = (
            ("HR", (0, 0.07 * sign, 0), (s, 0, s), (-0.611, 0.611), 20, 0.0056),
            ("hip_abduction", (-0.0348, 0, -0.0571), (-s, 0, s), (-0.611, 0.611), 20, 0.0056),
            ("HFE", (0.046, 0.0158 * sign, -0.046), (0, 1, 0), (-1.745, 0.524), 30, 0.007614),
            ("KFE", (0, 0.0742 * sign, -0.22), (0, 1, 0), (0, 2.0944), 30, 0.0056),
            ("FFE", (0, 0, -0.18), (0, 1, 0), (-0.524, 0.698), 20, 0.0056),
            ("FAA", (0.0175, 0, 0), (1, 0, 0), (-0.524, 0.524), 5, 0.0004941),
        )
        links = (
            (0.797, (-0.048, 0, -0.038), (0.00110, 0.00125, 0.00133), (0.039, 0.026, 0.042)),
            (0.897, (0.044, -0.010 * sign, -0.043), (0.00120, 0.00186, 0.00121), (0.038, 0.029, 0.041)),
            (2.689, (-0.001, 0.045 * sign, -0.060), (0.0182, 0.0190, 0.0060), (0.047, 0.040, 0.110)),
            (0.350, (-0.009, -0.002 * sign, -0.086), (0.00158, 0.00161, 0.00011), (0.021, 0.018, 0.092)),
            (0.099, (0.024, 0, -0.001), (0.000012, 0.000082, 0.000076), (0.028, 0.018, 0.018)),
            (0.507, (0.015, 0, -0.016), (0.00044, 0.00109, 0.00091), (0.080, 0.0275, 0.006)),
        )
        part = root
        for (name, pos, axis, bounds, effort, armature), (mass, center, inertia, size) in zip(joints, links):
            joint = f"robot/{side}_{name}"
            part = part.add_body(name=f"{joint}_link", pos=pos)
            part.mass, part.ipos, part.inertia, part.explicitinertial = mass, center, inertia, True
            passive = name == "FAA"
            friction = {"KFE": 0.8, "FFE": 1.0, "FAA": 0.1}.get(name, 0.3)
            part.add_joint(
                name=joint,
                axis=axis,
                range=bounds,
                armature=armature,
                damping=0.1 if passive else 1.5,
                frictionloss=friction,
                actfrcrange=(-effort, effort),
            )
            servo = spec.add_actuator(
                name=joint,
                target=joint,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
                ctrlrange=bounds,
            )
            servo.set_to_position(kp=1.0 if passive else 35.0)
            is_foot = name == "FAA"
            shape = part.add_geom(
                name=f"{joint}_box",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=size,
                pos=(0.0133, 0, -0.043) if is_foot else center,
                contype=int(is_foot),
                conaffinity=int(is_foot),
                rgba=(0.57, 0.61, 0.65, 1),
            )
            if is_foot:
                shape.quat = (math.cos(math.pi / 36), 0, -math.sin(math.pi / 36), 0)
        part.add_site(name=f"robot/{sole}_foot", pos=(0.0133, 0, -0.043))
        geom = mujoco.mjtObj.mjOBJ_GEOM
        mjcf_scene.build_contact_sensor(
            spec, f"feet_{sole}_found", (geom, f"{joint}_box"), (geom, "floor"), data=("found",)
        )
    spec.add_sensor(
        name="acceleration",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="robot/imu",
    )
    home = (-0.071, 0.103, -0.463, 0.983, -0.350, 0.126, 0.071, -0.103, -0.463, 0.983, -0.350, -0.126)
    z = 0.56 if bumps else 0.515
    spec.add_key(name="home", qpos=(0, 0, z, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=12, njmax=128)  # entity "robot", its soft joint limits 95% of each range


def track(env: Env) -> torch.Tensor:
    """Reward accurate velocity and foot-height tracking with the original twelve-joint posture."""
    walk = env.component(t1_velocity.Walk)
    data, command = env.sim.entity("robot").data, walk.command
    xy = (data.root_link_lin_vel_b[:, :2] - command[:, :2]).square().sum(1)
    yaw = (data.root_link_ang_vel_b[:, 2] - command[:, 2]).square()
    f = 1 - walk.phase.abs() / math.pi
    desired = 0.10 * f.square() * (3 - 2 * f)
    foot_z = data.site_pos_w[:, walk.feet, 2]
    feet_score = torch.exp(-100 * (foot_z - desired).square().sum(1))
    air = ((walk.air_time_before_landing - 0.2) * walk.landed).clamp(max=0.3).sum(1)
    pose = (data.joint_pos - data.default_joint_pos).reshape(env.num_envs, 2, 6)
    hip = pose[:, :, :2].abs().sum((1, 2))
    knee = pose[:, :, 3].abs().sum(1)
    joint = pose[:, :, (0, 1, 4, 5)].square().sum((1, 2)) + 0.01 * pose[:, :, 2:4].square().sum((1, 2))
    slip = data.root_link_vel_w[:, :2].norm(dim=1) * walk.contact.sum(1)
    costs = (
        0.15 * data.root_link_ang_vel_b[:, :2].square().sum(1)
        + data.projected_gravity_b[:, :2].square().sum(1)
        + 2.5e-5 * data.qfrc_actuator.abs().sum(1)
        + mdp.tilted(env, 0.0)
        + 0.25 * slip
        + 0.25 * hip * (command[:, 1].abs() > 0.1)
        + 0.1 * knee
        + joint
        + mdp.joint_pos_limits(env, soft=0.95)
    )
    return torch.exp(-2 * xy) + 0.5 * torch.exp(-2 * yaw) + feet_score + 2 * air * (command.norm(dim=1) > 0.1) - costs


BERKELEY_VELOCITY = replace(
    t1_velocity.T1_VELOCITY,
    scene=build_scene,
    actions=Action(t1_velocity.targets, device="robot", scale=0.5, push_max=2.0),
    rewards={"track_velocity": Reward(track, weight=1.0), "action_rate": Reward(mdp.action_rate_l2, weight=-0.01)},
    components={
        "walk": Use(
            t1_velocity.Walk,
            lateral_limit=1.0,
            frequency_high=1.5,
            angle_noise=(0.03, 0.03, 0.03, 0.05, 0.08, 0.03) * 2,
            contacts_per_foot=1,
        ),
    },
)
BERKELEY_VELOCITY_ROUGH = replace(BERKELEY_VELOCITY, scene=Build(build_scene, bumps=True))

__all__ = ["BERKELEY_VELOCITY", "BERKELEY_VELOCITY_ROUGH"]
