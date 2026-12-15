"""Command planar velocity and yaw with the authored ANYmal C model."""

from dataclasses import replace
from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Reward, Scene, Use
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion.quadruped import AnymalProfile, build_anymal_spec
from robokit.tasks.locomotion.velocity import (
    GO2_ROUGH_VELOCITY,
    GO2_VELOCITY,
    FootAirTime,
    HeightScan,
    build_velocity_scene,
    joint_effort,
    joint_targets,
    planar_base_cost,
    track_planar_velocity,
    track_yaw_rate,
)


def build_scene(
    rough: bool = False,
    timestep: float = 0.0025,
    *,
    height: float = 0.6,
    profile: Optional[AnymalProfile] = None,
    effort_drive: bool = False,
) -> Scene:
    """Fit ordered position drives, feet and thigh sensors to the existing ANYmal geometry."""
    legs = ("LF", "LH", "RF", "RH")
    authored = build_anymal_spec(legs, profile)
    robot = mujoco.MjSpec()
    robot.compiler.degree = authored.compiler.degree
    robot.worldbody.add_frame().attach_body(authored.body("base"), "robot/", "")
    for body in robot.bodies:
        body.gravcomp = 0
    for actuator in list(robot.actuators):
        robot.delete(actuator)
    for geom in robot.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
        if geom.type == mujoco.mjtGeom.mjGEOM_SPHERE:
            geom.name = geom.parent.name.replace("_SHANK", "_FOOT")
    home = {}
    for leg in legs:
        front = leg.endswith("F")
        for old, role, angle in (
            ("hip_abduction", "HAA", 0.0),
            ("hip_flexion", "HFE", 0.4 if front else -0.4),
            ("knee_flexion", "KFE", -0.8 if front else 0.8),
        ):
            joint = robot.joint(f"robot/{leg}_{old}")
            name = f"{leg}_{role}"
            joint.name = f"robot/{name}"
            home[name] = angle
            if effort_drive:
                mjcf_scene.motor(robot, joint.name, joint.name, gear=1.0, limits=(-80.0, 80.0))
            else:
                actuator = robot.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
                actuator.set_to_position(kp=75.0, kv=4.0)
                actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                actuator.forcerange = (-80.0, 80.0)
    feet = tuple((mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_FOOT") for leg in legs)
    thighs = tuple((mujoco.mjtObj.mjOBJ_BODY, f"{leg}_THIGH") for leg in legs)
    return build_velocity_scene(
        robot,
        "base",
        feet,
        home,
        height,
        rough,
        timestep=timestep,
        undesired=thighs,
        mass_scale=None if effort_drive else (0.8, 1.25),
    )


def thigh_contacts(env: Env, sensor: str = "undesired_contact", stride: int = 2) -> torch.Tensor:
    """Count monitored bodies exerting more than one newton on the terrain."""
    forces = env.sim.contact(sensor).data.force_history[stride - 1 :: stride][-3:]
    return (forces.norm(dim=-1) > 1.0).any(dim=0).sum(dim=1)


ANYMAL_C_VELOCITY = replace(
    GO2_VELOCITY,
    scene=build_scene,
    actions=Action(joint_targets, device="robot", scale=0.5),
    components={**GO2_VELOCITY.components, "swing_air_time": Use(FootAirTime, sensor_stride=2)},
    rewards={
        **{key: value for key, value in GO2_VELOCITY.rewards.items() if key != "standing_height"},
        "linear_tracking": Reward(track_planar_velocity, weight=1.0),
        "yaw_tracking": Reward(track_yaw_rate, weight=0.5),
        "flat_orientation": Reward(planar_base_cost, weight=-5.0, term="horizontal_gravity"),
        "joint_effort": Reward(joint_effort, weight=-2.5e-5),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.01),
        "swing_air_time": Reward(FootAirTime.score, weight=0.5),
        "thigh_contacts": Reward(thigh_contacts, weight=-1.0),
    },
)

ANYMAL_C_ROUGH_VELOCITY = replace(
    ANYMAL_C_VELOCITY,
    scene=Build(build_scene, rough=True),
    observations=GO2_ROUGH_VELOCITY.observations,
    components={**ANYMAL_C_VELOCITY.components, "scan": HeightScan},
    rewards={
        **ANYMAL_C_VELOCITY.rewards,
        "flat_orientation": Reward(planar_base_cost, weight=0.0, term="horizontal_gravity"),
        "joint_effort": Reward(joint_effort, weight=-1e-5),
        "swing_air_time": Reward(FootAirTime.score, weight=0.125),
    },
)
