"""Follow velocity commands with the reduced Cassie articulation."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Reset, Reward, Scene, Use
from robokit.tasks.locomotion.h1_velocity import Parts, torso_fall
from robokit.tasks.locomotion.velocity import (
    GO1_VELOCITY,
    FootAirTime,
    HeightScan,
    Terrain,
    VelocityCommand,
    build_velocity_scene,
    joint_effort,
    joint_targets,
    planar_base_cost,
    track_planar_velocity,
    track_yaw_rate,
    velocity_observations,
)


@dataclass(frozen=True)
class CassieLink:
    body: str
    joint: str
    offset: Tuple[float, float, float]
    axis: Tuple[float, float, float]
    bounds: Tuple[float, float]
    home: float
    mass: float
    com: Tuple[float, float, float]
    inertia: Tuple[float, float, float, float, float, float]
    gains: Tuple[float, float, float]


_LEG = (
    CassieLink("pelvis_rotation", "hip_abduction", (-0.049, 0.135, 0), (1, 0, 0), (-0.2618, 0.3927), 0.1,
               1.82, (0.0257, 0.0001, 0.0179), (0.00272, 0.00559, 0.00464, 7e-7, 1.5e-6, 2.6e-6), (100, 3, 200)),
    CassieLink("hip", "hip_rotation", (0, 0, -0.09), (0, 0, 1), (-0.3927, 0.3927), 0.0,
               1.17, (0, 0, 0.0557), (0.00608, 0.00644, 0.000842, 0, -2e-7, -6e-7), (100, 3, 200)),
    CassieLink("thigh", "hip_flexion", (0, 0, 0), (0, -1, 0), (-0.8727, 1.3963), 1.0,
               5.52, (0.0001, 0.0358, -0.0598), (0.0563, 0.0498, 0.018, 1.93e-5, -0.000284, -0.0117), (200, 6, 200)),
    CassieLink("shin", "thigh_joint", (0, -0.0045, -0.12), (0, -1, 0), (-2.8623, -0.6458), -1.8,
               0.577, (0.0012, -0.0002, -0.1834), (0.0341, 0.0341, 0.00036, -3e-7, -0.000334, -2e-7), (200, 6, 200)),
    CassieLink("tarsus", "ankle_joint", (0.02, 0, -0.4348), (0, -1, 0), (0.6458, 2.8623), 1.57,
               0.782, (-0.0306, 0.0013, -0.1105), (0.0231, 0.0239, 0.00113, -3.62e-5, 0.00288, -6.33e-5), (200, 6, 200)),
    CassieLink("toe", "toe_joint", (-0.04, 0, -0.408), (0, -1, 0), (-2.4435, -0.5236), -1.57,
               0.15, (0.0275, 0.0001, -0.0047), (0.010163, 0.020441, 0.010279, -2e-7, 9.86e-5, -1.5e-6), (20, 1, 20)),
)  # fmt: skip


def build_scene(rough: bool = False) -> Scene:
    """Build the measured twelve-hinge Cassie chain with pelvis and toe contacts."""
    from robot_descriptions import cassie_mj_description

    robot = mujoco.MjSpec()
    robot.compiler.degree = False
    mesh = Path(cassie_mj_description.PACKAGE_PATH) / "assets" / "pelvis.obj"
    robot.add_mesh(name="robot/pelvis_visual", file=str(mesh))
    pelvis = robot.worldbody.add_body(name="robot/pelvis")
    pelvis.add_freejoint(name="robot/root")
    pelvis.mass, pelvis.ipos = 10.33, (0.051, 0, 0.0276)
    pelvis.fullinertia = (0.09760, 0.08721, 0.11640, 0.000174, 0.03113, 0.000531)
    pelvis.explicitinertial = True
    pelvis.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="robot/pelvis_visual", quat=(0.707107, 0, 0, 0.707107),
        contype=0, conaffinity=0, group=2, rgba=(0.72, 0.72, 0.73, 1),
    )  # fmt: skip
    pelvis.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.25, 0, 0), contype=0, conaffinity=1, group=3, rgba=(0, 0, 0, 0),
    )  # fmt: skip
    home = {}
    feet = []
    for side, mirror in (("left", 1), ("right", -1)):
        body = pelvis
        for index, link in enumerate(_LEG):
            x, y, z = link.offset
            body = body.add_body(name=f"robot/{side}_{link.body}", pos=(x, mirror * y, z))
            x, y, z = link.com
            ixx, iyy, izz, ixy, ixz, iyz = link.inertia
            body.mass, body.ipos = link.mass, (x, mirror * y, z)
            body.fullinertia = (ixx, iyy, izz, mirror * ixy, ixz, mirror * iyz)
            body.explicitinertial = True
            lo, hi = link.bounds
            limits = (-hi, -lo) if index == 0 and mirror < 0 else (lo, hi)
            name = f"{link.joint}_{side}"
            joint = f"robot/{name}"
            body.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_HINGE, axis=link.axis, range=limits)
            kp, kv, effort = link.gains
            servo = robot.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            servo.set_to_position(kp=kp, kv=kv)
            servo.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            servo.forcerange = (-effort, effort)
            home[name] = link.home * mirror if index == 0 else link.home
            if index + 1 < len(_LEG):
                x, y, z = _LEG[index + 1].offset
                if x or y or z:
                    body.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, x, mirror*y, z), size=(0.024, 0, 0),
                        contype=0, conaffinity=0, group=2, rgba=(0.26, 0.28, 0.30, 1),
                    )  # fmt: skip
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=(0.03, 0, -0.03), size=(0.02, 0.0625, 0),
            quat=(0.0003725, 0.9357564, 0.0001404, -0.3526468), contype=0, conaffinity=1, group=3,
        )  # fmt: skip
        feet.append((mujoco.mjtObj.mjOBJ_BODY, f"{side}_toe"))
    return build_velocity_scene(robot, "pelvis", tuple(feet), home, 0.9, rough, timestep=0.0025, mass_scale=(1.0, 1.25))


class CassieParts(Parts):
    """Cassie's joint groups (`Parts`): its hips, its hip rotations and its toes."""

    def __init__(self, env: Env):
        names = env.sim.entity("robot").joint_names
        self.groups = {
            key: tuple(i for i, name in enumerate(names) if name.startswith(prefix))
            for key, prefix in (
                ("hips", ("hip_abduction", "hip_rotation")),
                ("hip_yaw", ("hip_rotation",)),
                ("toes", ("toe_joint",)),
            )
        }

    def toe_limits(self, env: Env) -> torch.Tensor:
        """Penalize excursions outside the toes' soft position limits."""
        toes = list(self.groups["toes"])
        data = env.sim.entity("robot", 0.9).data
        lo, hi = data.soft_joint_pos_limits[toes].T
        q = data.joint_pos[:, toes]
        return ((lo - q).clamp(min=0) + (q - hi).clamp(min=0)).sum(1)


def swing_variance(env: Env) -> torch.Tensor:
    """Penalize uneven completed foot swing and stance times during walking."""
    feet = env.component(FootAirTime)
    moving = env.component(VelocityCommand).command[:, :2].norm(dim=1) > 0.1
    return moving * (feet.last_air_time.clamp(max=0.5).var(dim=1) + feet.last_contact_time.clamp(max=0.5).var(dim=1))


CASSIE_VELOCITY = replace(
    GO1_VELOCITY,
    scene=build_scene,
    actions=Action(joint_targets, device="robot", scale=0.5),
    resets={"state": Reset(Terrain.spawn, scale=(1.0, 1.0))},
    components={
        **GO1_VELOCITY.components,
        "swing_air_time": Use(FootAirTime, biped=True, threshold=0.3, sensor_stride=2),
        "parts": CassieParts,
    },
    rewards={
        **GO1_VELOCITY.rewards,
        "linear_tracking": Reward(track_planar_velocity, weight=2.0),
        "yaw_tracking": Reward(track_yaw_rate, weight=1.0),
        "joint_effort": Reward(joint_effort, weight=-5e-6),
        "joint_acceleration": Reward(mdp.joint_acc_l2, weight=-3.75e-7),
        "action_rate": Reward(mdp.action_rate_l2, weight=-0.015),
        "swing_air_time": Reward(FootAirTime.score, weight=5.0),
        "swing_variance": Reward(swing_variance, weight=-10.0),
        "hip_deviation": Reward(CassieParts.joint_cost, weight=-0.2, group="hip_yaw"),
        "toe_deviation": Reward(CassieParts.joint_cost, weight=-0.2, group="toes"),
        "toe_limits": Reward(CassieParts.toe_limits, weight=-1.0),
        "fall": Reward(torso_fall, weight=-200.0),
    },
)

CASSIE_ROUGH_VELOCITY = replace(
    CASSIE_VELOCITY,
    scene=Build(build_scene, rough=True),
    observations=velocity_observations(rough=True),
    components={**CASSIE_VELOCITY.components, "scan": HeightScan},
    rewards={
        **CASSIE_VELOCITY.rewards,
        "flat_orientation": Reward(planar_base_cost, weight=0.0, term="horizontal_gravity"),
        "swing_air_time": Reward(FootAirTime.score, weight=2.5),
        "swing_variance": Reward(swing_variance, weight=-5.0),
        "hip_deviation": Reward(CassieParts.joint_cost, weight=-0.2, group="hips"),
    },
)
