"""Track forward and yaw velocity commands with the Unitree H1."""

from dataclasses import replace
from typing import Dict, List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.humanoids import unitree_h1
from robokit.env import Action, Build, Component, Env, Reset, Reward, Scene, Use
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion.velocity import (
    GO2_VELOCITY,
    Command,
    FootAirTime,
    HeightScan,
    Terrain,
    VelocityCommand,
    build_velocity_scene,
    joint_targets,
    planar_base_cost,
    velocity_observations,
)


MOTORS = {  # home position (rad), position gain, damping gain, force limit (Nm) of each joint pair
    "hip_yaw": (0.0, 150.0, 5.0, 300.0),
    "hip_roll": (0.0, 150.0, 5.0, 300.0),
    "hip_pitch": (-0.28, 200.0, 5.0, 300.0),
    "knee": (0.79, 200.0, 5.0, 300.0),
    "ankle": (-0.52, 20.0, 4.0, 100.0),
    "torso": (0.0, 200.0, 5.0, 300.0),
    "shoulder_pitch": (0.28, 40.0, 10.0, 300.0),
    "shoulder_roll": (0.0, 40.0, 10.0, 300.0),
    "shoulder_yaw": (0.0, 40.0, 10.0, 300.0),
    "elbow": (0.52, 40.0, 10.0, 300.0),
}


def build_scene(rough: bool = False) -> Scene:
    """The H1 URDF with leg position actuators, foot capsules and torso contact on the selected terrain."""
    robot = mjcf_scene.build_robot_spec(unitree_h1.URDF_PATH, prefix="robot/")
    for geom in list(robot.geoms):
        robot.delete(geom)
    for mesh in list(robot.meshes):
        robot.delete(mesh)
    home = {}
    for joint in robot.joints:
        name = joint.name.removeprefix("robot/")
        value, kp, kv, effort = MOTORS[name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")]
        home[name] = value
        actuator = robot.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=kp, kv=kv)
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = (-effort, effort)
    robot.body("robot/pelvis").add_freejoint(name="robot/root")
    for side in ("left", "right"):
        ankle = robot.body(f"robot/{side}_ankle_link")
        for i, xy in enumerate(((-0.033, 0.118), (0.025, 0.14))):
            x0, x1 = xy
            y = 0.026 if i else -0.026
            ankle.add_geom(
                name=f"robot/{side}_sole_{i}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(x0, y, -0.055, x1, y, -0.055),
                size=(0.016, 0, 0),
                contype=0,
                conaffinity=1,
                mass=0.0,
            )
    robot.body("robot/torso_link").add_geom(
        name="robot/trunk_collision",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=(0, 0, 0.12, 0, 0, 0.43),
        size=(0.12, 0, 0),
        contype=0,
        conaffinity=1,
        mass=0.0,
    )
    feet = tuple((mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_link") for side in ("left", "right"))
    return build_velocity_scene(robot, "torso_link", feet, home, 1.05, rough)


class Parts(Component):
    """The H1's joint groups, indices into its joints, and its feet (ankle links), indices into its bodies."""

    def __init__(self, env: Env):
        entity = env.sim.entity("robot")
        self.groups: Dict[str, Tuple[int, ...]] = {
            "ankle": tuple(i for i, name in enumerate(entity.joint_names) if name.endswith("_ankle_joint")),
            "hip": tuple(
                i for i, name in enumerate(entity.joint_names) if name.endswith(("_hip_yaw_joint", "_hip_roll_joint"))
            ),
            "arm": tuple(
                i for i, name in enumerate(entity.joint_names) if "shoulder" in name or name.endswith("_elbow_joint")
            ),
            "torso": (entity.joint_names.index("torso_joint"),),
        }
        self.feet: List[int] = entity.find_bodies(["left_ankle_link", "right_ankle_link"])

    def feet_slide(self, env: Env) -> torch.Tensor:
        """Sum the planar speed of ankle links whose feet touch the ground."""
        velocity = env.sim.entity("robot").data.body_link_lin_vel_w[:, self.feet, :2]
        grounded = env.component(FootAirTime).contact_time > 0
        return (velocity.norm(dim=2) * grounded).sum(1)

    def joint_cost(self, env: Env, group: str) -> torch.Tensor:
        """The selected joints' absolute deviation from neutral or violation of the ankle limits."""
        joints = self.groups[group]
        robot = env.sim.entity("robot", 0.9).data
        q = robot.joint_pos[:, joints]
        if group == "ankle":
            lo, hi = robot.soft_joint_pos_limits[list(joints)].T
            return ((lo - q).clamp(min=0.0) + (q - hi).clamp(min=0.0)).sum(1)
        return (q - robot.default_joint_pos[list(joints)]).abs().sum(1)


def track_velocity(env: Env, angular: bool = False) -> torch.Tensor:
    """Match planar speed in the heading frame or yaw rate in the world frame."""
    robot = env.sim.entity("robot").data
    velocity = robot.root_link_vel_w
    command = env.component(VelocityCommand).command
    if angular:
        squared_error = (command[:, 2] - velocity[:, 5]).square()
    else:
        c, s = robot.heading_w.cos(), robot.heading_w.sin()
        x, y = velocity[:, 0], velocity[:, 1]
        local = torch.stack((c * x + s * y, c * y - s * x), 1)
        squared_error = (command[:, :2] - local).square().sum(1)
    return (-4.0 * squared_error).exp()


def swing_variance(env: Env) -> torch.Tensor:
    """Penalize differences in the feet's air and contact times while commanded to move."""
    feet = env.component(FootAirTime)
    moving = env.component(VelocityCommand).command[:, :2].norm(dim=1) > 0.1
    return moving * (feet.last_air_time.var(dim=1, correction=0) + feet.last_contact_time.var(dim=1, correction=0))


def torso_fall(env: Env) -> torch.Tensor:
    """Report a fall on the step where the torso first meets the ground."""
    return env.terminated


H1_VELOCITY = replace(
    GO2_VELOCITY,
    scene=build_scene,
    actions=Action(joint_targets, device="robot", scale=0.5),
    resets={"state": Reset(Terrain.spawn, scale=(1.0, 1.0))},
    components={
        **GO2_VELOCITY.components,
        "command": Use(Command, x=(0.0, 1.0), y=(0.0, 0.0)),
        "swing_air_time": Use(FootAirTime, biped=True, threshold=0.6),
        "parts": Parts,
    },
    rewards={
        "linear_tracking": Reward(track_velocity, weight=1.0),
        "yaw_tracking": Reward(track_velocity, weight=1.0, angular=True),
        "roll_pitch_rates": Reward(planar_base_cost, weight=-0.05, term="roll_pitch_rate"),
        "flat_orientation": Reward(planar_base_cost, weight=-1.0, term="horizontal_gravity"),
        "joint_acceleration": Reward(mdp.joint_acc_l2, weight=-1.25e-7),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.005),
        "swing_air_time": Reward(FootAirTime.score, weight=1.0),
        "stance_slide": Reward(Parts.feet_slide, weight=-0.25),
        "hip_deviation": Reward(Parts.joint_cost, weight=-0.2, group="hip"),
        "arm_deviation": Reward(Parts.joint_cost, weight=-0.2, group="arm"),
        "torso_deviation": Reward(Parts.joint_cost, weight=-0.1, group="torso"),
        "ankle_limits": Reward(Parts.joint_cost, weight=-1.0, group="ankle"),
        "fall": Reward(torso_fall, weight=-200.0),
        "swing_variance": Reward(swing_variance, weight=-2.0),
    },
)

H1_ROUGH_VELOCITY = replace(
    H1_VELOCITY,
    scene=Build(build_scene, rough=True),
    observations=velocity_observations(rough=True),
    components={
        **H1_VELOCITY.components,
        "swing_air_time": Use(FootAirTime, biped=True, threshold=0.4),
        "scan": Use(HeightScan, body="torso_link"),
    },
    rewards={
        **{name: reward for name, reward in H1_VELOCITY.rewards.items() if name != "swing_variance"},
        "swing_air_time": Reward(FootAirTime.score, weight=0.25),
    },
)
