"""Track velocity commands with the 37-joint Unitree G1 on flat and rough terrain."""

from dataclasses import replace
from typing import Dict, List

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Observation, Reset, Reward, Scene, Use
from robokit.sim import Sim, SimDriver
from robokit.tasks.locomotion.g1_stand import build_spec
from robokit.tasks.locomotion.h1_velocity import Parts, torso_fall, track_velocity
from robokit.tasks.locomotion.velocity import (
    GO2_VELOCITY,
    Command,
    FootAirTime,
    HeightScan,
    Terrain,
    build_velocity_scene,
    planar_base_cost,
    velocity_observations,
)


_JOINTS = (
    *(f"{side}_{part}_joint" for side in ("left", "right") for part in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    )),
    "torso_joint",
    *(f"{side}_{part}_joint" for side in ("left", "right") for part in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll",
        "five", "six", "three", "four", "zero", "one", "two",
    )),
)  # fmt: skip
_FINGERS = ("zero", "one", "two", "three", "four", "five", "six")


def build_scene(rough: bool = False) -> Scene:
    """Reuse the original G1 hinges and equip the robot with sole and torso collision boxes."""
    robot = build_spec(prefix="robot/", standing=False)
    for geom in robot.geoms:
        geom.group = 2
    for body, center, half_size in (
        ("left_ankle_roll_link", (0.0359, 0.0, -0.0252), (0.10155, 0.03275, 0.00925)),
        ("right_ankle_roll_link", (0.0359, 0.0, -0.0252), (0.10155, 0.03275, 0.00925)),
        ("torso_link", (-0.0062, 0.0, 0.1648), (0.0600, 0.1101, 0.1449)),
    ):
        robot.body(f"robot/{body}").add_geom(
            name=f"robot/{body}_collision",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=center,
            size=half_size,
            contype=0,
            conaffinity=1,
            group=3,
            priority=1,
            friction=(0.8, 0.005, 0.0001),
            mass=0,
        )
    home = {}
    for joint in robot.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = joint.name.removeprefix("robot/")
        side, _, part = name.removesuffix("_joint").partition("_")
        if not part:
            part = side
        sign = -1 if side == "right" else 1
        q = {
            "hip_pitch": -0.20, "knee": 0.42, "ankle_pitch": -0.23, "elbow_pitch": 0.87,
            "shoulder_pitch": 0.35, "shoulder_roll": 0.16 * sign, "one": 1.0 * sign, "two": 0.52 * sign,
        }.get(part, 0.0)  # fmt: skip
        home[name] = q
        if part.startswith("ankle"):
            kp, kv, effort = 20.0, 2.0, 20.0
        elif part.startswith(("shoulder", "elbow")) or part in _FINGERS:
            kp, kv, effort = 40.0, 10.0, 300.0
        else:
            kp, kv, effort = (150.0 if part in ("hip_yaw", "hip_roll") else 200.0), 5.0, 300.0
        target = f"robot/{name}"
        joint.armature = 0.001 if part in _FINGERS else 0.01
        actuator = robot.add_actuator(name=target, target=target, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=kp, kv=kv)
        actuator.forcerange = (-effort, effort)
    feet = tuple((mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link") for side in ("left", "right"))
    return build_velocity_scene(robot, "torso_link", feet, home, 0.74, rough)


class StandardParts(Parts):
    """The G1's joint groups and feet (`Parts`), its joints in policy order (`_JOINTS`) and their home angles."""

    def __init__(self, env: Env):
        entity = env.sim.entity("robot")
        names = entity.joint_names
        self.policy_joints = torch.tensor([names.index(name) for name in _JOINTS], device=env.device)
        self.groups = {
            "ankle": tuple(i for i, name in enumerate(names) if "_ankle_" in name),
            "hip": tuple(i for i, name in enumerate(names) if name.endswith(("_hip_yaw_joint", "_hip_roll_joint"))),
            "arm": tuple(i for i, name in enumerate(names) if "_shoulder_" in name or "_elbow_" in name),
            "fingers": tuple(i for i, name in enumerate(names) if name.split("_")[1] in _FINGERS),
            "torso": (names.index("torso_joint"),),
            "leg": tuple(i for i, name in enumerate(names) if "_hip_" in name or name.endswith("_knee_joint")),
        }
        self.feet = entity.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"])
        self.home = entity.data.default_joint_pos[self.policy_joints]

    def joint_state(self, env: Env, velocity: bool = False) -> torch.Tensor:
        """Read relative angles or velocities in G1 policy joint order."""
        value = mdp.joint_vel(env) if velocity else mdp.joint_pos(env)
        return value[:, self.policy_joints]

    def joint_dynamics_cost(self, env: Env, effort: bool = False, ankles: bool = False) -> torch.Tensor:
        """Sum squared lower-body accelerations or applied torques."""
        data, groups = env.sim.entity("robot").data, self.groups
        joints = list(groups["leg"] + (groups["ankle"] if ankles else ()))
        if effort:
            values = data.qfrc_actuator[:, joints]
        else:
            values = env.sim.data.torch.qacc[:, data.joint_v_adr[joints]]
        return values.square().sum(dim=1)

    def joint_target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Offset the home pose by half a radian per unit action, in G1 policy joint order."""
        return self.home + 0.5 * action


def _observations(rough: bool = False) -> Dict[str, List[Observation]]:
    """Keep the shared velocity observations and order joint vectors to match the action interface."""
    groups = velocity_observations(rough)
    for terms in groups.values():
        terms[4] = Observation(StandardParts.joint_state, noise=terms[4].noise, pure=True)
        terms[5] = Observation(StandardParts.joint_state, noise=terms[5].noise, pure=True, velocity=True)
    return groups


def _driver(sim: Sim) -> SimDriver:
    """Read and command the joints in the G1 policy order."""
    return SimDriver(sim, tuple(f"robot/{name}" for name in _JOINTS))


G1_STANDARD_FLAT = replace(
    GO2_VELOCITY,
    scene=build_scene,
    devices={"robot": _driver},
    actions=Action(StandardParts.joint_target, device="robot"),
    observations=_observations(),
    resets={"state": Reset(Terrain.spawn, scale=(1.0, 1.0))},
    components={
        **GO2_VELOCITY.components,
        "command": Use(Command, x=(0.0, 1.0), y=(-0.5, 0.5)),
        "swing_air_time": Use(FootAirTime, biped=True, threshold=0.4),
        "parts": StandardParts,
    },
    rewards={
        "linear_tracking": Reward(track_velocity, weight=1.0),
        "yaw_tracking": Reward(track_velocity, weight=1.0, angular=True),
        "vertical_speed": Reward(planar_base_cost, weight=-0.2, term="vertical_speed"),
        "roll_pitch_rates": Reward(planar_base_cost, weight=-0.05, term="roll_pitch_rate"),
        "flat_orientation": Reward(planar_base_cost, weight=-1.0, term="horizontal_gravity"),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.005),
        "joint_acceleration": Reward(StandardParts.joint_dynamics_cost, weight=-1.0e-7),
        "joint_effort": Reward(StandardParts.joint_dynamics_cost, weight=-2.0e-6, effort=True),
        "swing_air_time": Reward(FootAirTime.score, weight=0.75),
        "stance_slide": Reward(StandardParts.feet_slide, weight=-0.1),
        "ankle_limits": Reward(StandardParts.joint_cost, weight=-1.0, group="ankle"),
        "hip_deviation": Reward(StandardParts.joint_cost, weight=-0.1, group="hip"),
        "arm_deviation": Reward(StandardParts.joint_cost, weight=-0.1, group="arm"),
        "finger_deviation": Reward(StandardParts.joint_cost, weight=-0.05, group="fingers"),
        "torso_deviation": Reward(StandardParts.joint_cost, weight=-0.1, group="torso"),
        "fall": Reward(torso_fall, weight=-200.0),
    },
)
G1_STANDARD_ROUGH = replace(
    G1_STANDARD_FLAT,
    scene=Build(build_scene, rough=True),
    observations=_observations(rough=True),
    components={
        **G1_STANDARD_FLAT.components,
        "command": Use(Command, x=(0.0, 1.0), y=(0.0, 0.0)),
        "scan": Use(HeightScan, body="torso_link"),
    },
    rewards={
        **G1_STANDARD_FLAT.rewards,
        "yaw_tracking": Reward(track_velocity, weight=2.0, angular=True),
        "vertical_speed": Reward(planar_base_cost, weight=0.0, term="vertical_speed"),
        "joint_acceleration": Reward(StandardParts.joint_dynamics_cost, weight=-1.25e-7),
        "joint_effort": Reward(StandardParts.joint_dynamics_cost, weight=-1.5e-7, effort=True, ankles=True),
        "swing_air_time": Reward(FootAirTime.score, weight=0.25),
    },
)
