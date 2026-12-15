"""Follow velocity commands with the Unitree A1 on flat and rough ground."""

from dataclasses import replace
from typing import Dict, List

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, Observation, Reward, Scene, Use
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.tasks.locomotion.velocity import (
    GO1_VELOCITY,
    FootAirTime,
    HeightScan,
    build_velocity_scene,
    planar_base_cost,
    velocity_observations,
)


_A1_JOINTS = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))


def build_scene(rough: bool = False) -> Scene:
    """Load the licensed A1 meshes and fit its measured velocity-tracking articulation and colliders."""
    from robot_descriptions import a1_mj_description

    robot = mjcf_scene.build_robot_spec(a1_mj_description.MJCF_PATH, prefix="robot/")
    for joint in robot.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            joint.name = "robot/root"
        else:
            if isinstance(joint.damping, float):
                joint.damping = 0.0
            else:
                joint.damping[:] = 0.0
            joint.armature = 0.0
            joint.frictionloss = 0.0
    for geom in list(robot.geoms):
        if geom.group == 3:
            robot.delete(geom)
    box = mujoco.mjtGeom.mjGEOM_BOX
    sphere = mujoco.mjtGeom.mjGEOM_SPHERE
    robot.body("robot/trunk").add_geom(
        type=box, pos=(0.03, 0, 0), size=(0.245, 0.08, 0.057), mass=0.0, contype=0, conaffinity=1, group=3,
    )  # fmt: skip
    feet, home = [], {}
    for leg in ("FL", "FR", "RL", "RR"):
        fore, side = (1 if leg.startswith("F") else -1), (1 if leg.endswith("L") else -1)
        hip, thigh, calf = (robot.body(f"robot/{leg}_{part}") for part in ("hip", "thigh", "calf"))
        hip.pos[0], thigh.pos[1] = fore * 0.1805, side * 0.0838
        thigh.add_geom(
            type=box, pos=(0, 0, -0.1), size=(0.017, 0.01225, 0.05),
            mass=0.0, contype=0, conaffinity=1, group=3,
        )  # fmt: skip
        calf.add_geom(
            type=box, pos=(0, 0, -0.1), size=(0.008, 0.008, 0.1),
            mass=0.0, contype=0, conaffinity=1, group=3,
        )  # fmt: skip
        foot = f"{leg}_foot"
        calf.add_geom(
            name=f"robot/{foot}", type=sphere, pos=(0, 0, -0.2), size=(0.02, 0, 0), friction=(0.8, 0.005, 0.0001),
            mass=0.0, contype=0, conaffinity=1, group=3,
        )  # fmt: skip
        feet.append((mujoco.mjtObj.mjOBJ_GEOM, foot))
        home.update({f"{leg}_hip_joint": side * 0.1, f"{leg}_thigh_joint": 0.8 if fore == 1 else 1.0,
                     f"{leg}_calf_joint": -1.5})  # fmt: skip
    for actuator in robot.actuators:
        actuator.set_to_position(kp=25.0, kv=0.5)
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange[:] = (-33.5, 33.5)
    return build_velocity_scene(robot, "trunk", tuple(feet), home, 0.42, rough, timestep=0.0025, com_range=(0.05, 0.05, 0.01), njmax=None if rough else 144)  # fmt: skip


def _build_driver(sim: Sim) -> SimDriver:
    """Expose the same leg order for actions and observations across the two formats."""
    return SimDriver(sim, [f"robot/{name}" for name in _A1_JOINTS])


class JointOrder(Component):
    """The A1's joints in policy order (`_A1_JOINTS`), as indices into the robot's joints."""

    def __init__(self, env: Env):
        self.order: List[int] = [env.sim.entity("robot").joint_names.index(name) for name in _A1_JOINTS]

    def observe(self, env: Env, velocity: bool = False) -> torch.Tensor:
        """Read the measured joint velocity or position offset in policy order."""
        state = mdp.joint_vel(env) if velocity else mdp.joint_pos(env)
        return state[:, self.order]

    def target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Use a quarter-radian residual around the home joint position."""
        return env.sim.entity("robot").data.default_joint_pos[self.order] + 0.25 * action


def _a1_observations(rough: bool = False) -> Dict[str, List[Observation]]:
    groups = velocity_observations(rough)
    for name, terms in groups.items():
        policy = name == "policy"
        terms[4] = Observation(JointOrder.observe, noise=0.01 if policy else 0.0, pure=True)
        terms[5] = Observation(JointOrder.observe, noise=1.5 if policy else 0.0, pure=True, velocity=True)
    return groups


A1_VELOCITY = replace(
    GO1_VELOCITY,
    scene=build_scene,
    devices={"robot": _build_driver},
    actions=Action(JointOrder.target, device="robot"),
    observations=_a1_observations(),
    components={**GO1_VELOCITY.components, "swing_air_time": Use(FootAirTime, sensor_stride=2), "joints": JointOrder},
)

A1_ROUGH_VELOCITY = replace(
    A1_VELOCITY,
    scene=Build(build_scene, rough=True),
    observations=_a1_observations(rough=True),
    components={**A1_VELOCITY.components, "scan": HeightScan},
    rewards={
        **A1_VELOCITY.rewards,
        "flat_orientation": Reward(planar_base_cost, weight=0.0, term="horizontal_gravity"),
        "swing_air_time": Reward(FootAirTime.score, weight=0.01),
    },
)
