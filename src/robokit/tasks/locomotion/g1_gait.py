"""The Unitree G1 tracks a twist command and a biped gait on flat or uneven ground."""

import math
from dataclasses import replace

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import unitree_g1
from robokit.env import Action, Build, Env, Reward, Scene, Termination, Use
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion import t1_velocity


def build_scene(bumps: bool = False) -> Scene:
    """Build the RoboKit G1 with position drives, flat soles and selected self-contacts ("hands", "cross")."""
    robot = mjcf_scene.build_robot_spec(unitree_g1.MJCF_PATH, prefix="robot/")
    for geom in robot.geoms:
        geom.contype = geom.conaffinity = 0
    for item in list(robot.sensors) + list(robot.actuators) + list(robot.pairs):
        robot.delete(item)
    for joint in robot.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = joint.name
        if "wrist" in name or "ankle_roll" in name:
            kp, damping = 2.0, 0.2
        elif "ankle_pitch" in name:
            kp, damping = 20.0, 1.0
        else:
            kp, damping = 75.0, 2.0
        if "knee" in name or "hip_roll" in name:
            force = 139.0
        elif "hip" in name or "waist_yaw" in name:
            force = 88.0
        elif "ankle" in name or "waist" in name:
            force = 50.0
        else:
            force = 5.0 if "wrist_pitch" in name or "wrist_yaw" in name else 25.0
        joint.damping[0] = damping
        joint.frictionloss, joint.actfrcrange = 0.1, (-force, force)
        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
        servo = robot.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            ctrlrange=joint.range,
        )
        servo.set_to_position(kp=kp)
    for side in ("left", "right"):
        foot = robot.body(f"robot/{side}_ankle_roll_link")
        robot.site(f"robot/{side}_foot").pos = (0, 0, 0)
        foot.add_geom(
            name=f"robot/{side}_sole",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(0.04, 0, -0.029),
            size=(0.09, 0.03, 0.008),
            mass=0,
            contype=0,
            conaffinity=0,
        )
    spec = mjcf_scene.build_scene_spec([(robot, (0, 0, 0, 1, 0, 0, 0))], floor=False, timestep=0.002)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    spec.option.iterations, spec.option.ls_iterations = 3, 5
    if bumps:
        height = np.random.default_rng(0).random((101, 101))
        height = (2 * height + np.roll(height, 1, 0) + np.roll(height, 1, 1)) / 4
        spec.add_hfield(name="bumps", size=(10, 10, 0.05, 1), nrow=101, ncol=101, userdata=height.ravel().tolist())
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="bumps")
    else:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
    kind = mujoco.mjtObj.mjOBJ_GEOM
    for side in ("left", "right"):
        sole = f"robot/{side}_sole"
        spec.add_pair(geomname1=sole, geomname2="floor", condim=3, friction=(0.6, 0.6, 0.005, 0.0001, 0.0001))
        mjcf_scene.build_contact_sensor(spec, f"feet_{side}_found", (kind, sole), (kind, "floor"), data=("found",))
        hand, thigh = f"robot/{side}_hand_collision", f"robot/{side}_thigh_collision"
        spec.add_pair(geomname1=hand, geomname2=thigh, condim=1)
        mjcf_scene.build_contact_sensor(spec, f"hands_{side}_found", (kind, hand), (kind, thigh), data=("found",))
        spec.add_sensor(
            name=f"{side}_foot_force",
            type=mujoco.mjtSensor.mjSENS_FORCE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"robot/{side}_foot",
        )
    spec.add_pair(geomname1="robot/left_sole", geomname2="robot/right_sole", condim=1)
    mjcf_scene.build_contact_sensor(
        spec, "cross_soles_found", (kind, "robot/left_sole"), (kind, "robot/right_sole"), data=("found",)
    )
    spec.add_sensor(
        name="acceleration",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="robot/imu_in_pelvis",
    )
    leg = (-0.1, 0, 0, 0.3, -0.2, 0) * 2
    arms = (0.2, 0.2, 0, 1.28, 0, 0, 0, 0.2, -0.2, 0, 1.28, 0, 0, 0)
    home = (*leg, 0, 0, 0, *arms)
    z = 0.83 if bumps else 0.785
    spec.add_key(name="home", qpos=(0, 0, z, 1, 0, 0, 0, *home), ctrl=home)
    return Scene(spec, key="home", nconmax=12, njmax=90)  # entity "robot", its soft joint limits 95% of each range


def fallen(env: Env) -> torch.Tensor:
    """End the episode if the torso turns over or the soles touch each other."""
    return mdp.tilted(env, 0.0, body="torso_link") | mdp.contact(env, sensor="cross").bool()


def track(env: Env) -> torch.Tensor:
    """Track speed and foot lifts while penalizing tilt, foot load and awkward stance."""
    walk, entity = env.component(t1_velocity.Walk), env.sim.entity("robot")
    robot, command, torso = entity.data, walk.command, entity.find_bodies(["torso_link"])[0]
    xy = (robot.root_link_lin_vel_b[:, :2] - command[:, :2]).square().sum(1)
    yaw = (robot.root_link_ang_vel_b[:, 2] - command[:, 2]).square()
    f = 1 - walk.phase.abs() / math.pi
    desired = 0.15 * f.square() * (3 - 2 * f)
    feet_height = robot.site_pos_w[:, walk.feet, 2]
    footsteps = torch.exp(-100 * (feet_height - desired).square().sum(1))
    air = ((walk.air_time_before_landing - 0.2) * walk.landed).clamp(max=0.3).sum(1)
    pose = mdp.joint_pos(env)
    hip = pose[:, (1, 7)].abs().sum(1) * (command[:, 1] <= 0.1) + pose[:, (2, 8)].abs().sum(1)
    knee = pose[:, (3, 9)].abs().sum(1)
    slip = robot.root_link_vel_w[:, :2].norm(dim=1) * walk.contact.sum(1)
    up = robot.body_link_mat_w[:, torso, :2, 2]
    torso_rate = robot.body_link_ang_vel_w[:, torso, :2]
    force = sum(
        (env.sim.get_sensor(f"{side}_foot_force")[:, 2].abs() - 500.0).clamp_min(0) for side in ("left", "right")
    )
    costs = (
        0.15 * torso_rate.square().sum(1)
        + 2 * up.square().sum(1)
        + 0.25 * slip
        + 100 * fallen(env)
        + (command.norm(dim=1) < 0.01) * pose.abs().sum(1)
        + 0.1 * mdp.contact(env, sensor="hands")
        + 0.01 * force
        + 0.25 * hip
        + 0.1 * knee
        + 0.1 * pose.square().sum(1)
        + mdp.joint_pos_limits(env, soft=0.95)
    )
    return torch.exp(-4 * xy) + 0.75 * torch.exp(-4 * yaw) + footsteps + 2 * air * (command.norm(dim=1) > 0.1) - costs


G1_GAIT = replace(
    t1_velocity.T1_VELOCITY,
    scene=build_scene,
    actions=Action(t1_velocity.targets, device="robot", scale=0.5, push_max=2.0),
    rewards={"track_velocity": Reward(track, weight=1.0)},
    terminations={**t1_velocity.T1_VELOCITY.terminations, "fallen": Termination(fallen)},
    components={
        "walk": Use(t1_velocity.Walk, lateral_limit=0.5, frequency_high=1.5, contacts_per_foot=1),
    },
)
G1_GAIT_ROUGH = replace(G1_GAIT, scene=Build(build_scene, bumps=True))

__all__ = ["G1_GAIT", "G1_GAIT_ROUGH"]
