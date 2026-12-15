"""Move a flower into the vase's target volume with a floating Ability Hand."""

import math
from dataclasses import dataclass, replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots.end_effectors import ability_hand
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import RenderConfig, Sim, SimDriver, mjcf_scene


@dataclass(frozen=True)
class Flower:
    """The control step, reset distribution, and insertion goal."""

    dt: float = 0.05
    home: Tuple[float, ...] = (-0.242, 0, 0.016, -0.352413, -0.258145, -0.635074, 0.637062)
    low: Tuple[float, ...] = (-0.30, -0.25, 0.25)
    high: Tuple[float, ...] = (-0.20, -0.15, 0.35)
    digits: Tuple[str, ...] = ("index", "middle", "ring", "pinky")
    translation: Tuple[str, ...] = ("root_x_axis_joint", "root_y_axis_joint", "root_z_axis_joint")
    rotation: Tuple[str, ...] = ("root_x_rot_joint", "root_y_rot_joint", "root_z_rot_joint")

    @property
    def commands(self) -> Tuple[str, ...]:
        """Positions commanded by the policy, with one command per coupled finger."""
        return (*self.translation, *self.rotation, *(f"{d}_q1" for d in self.digits), "thumb_q1", "thumb_q2")


FLOWER = Flower()


class AbilityDriver(SimDriver):
    """Read all hand joints while exposing the six base and six finger commands."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = FLOWER.commands


def build_scene(pixels: bool = False) -> Scene:
    """Mount RoboKit's Ability Hand above an independently modeled hollow vase and stem."""
    hand = mjcf_scene.build_robot_spec(ability_hand.MJCF_PATH_RIGHT, prefix="hand/")
    for equality in tuple(hand.equalities):
        hand.delete(equality)
    for actuator in tuple(hand.actuators):
        hand.delete(actuator)
    root = hand.body("hand/base_link")
    for name, axis, slide in zip(
        (*FLOWER.translation, *FLOWER.rotation), (*np.eye(3), *np.eye(3)), (True, True, True, False, False, False)
    ):
        root.add_joint(
            name="hand/" + name,
            axis=axis,
            type=mujoco.mjtJoint.mjJNT_SLIDE if slide else mujoco.mjtJoint.mjJNT_HINGE,
            range=(-20, 20),
            armature=0.02,
            damping=10,
            frictionloss=0.1,
        )
    fixed = math.sqrt(0.5)
    spec = mjcf_scene.build_scene_spec([(hand, (0, 0, 0.25, 0, fixed, 0, -fixed))], timestep=FLOWER.dt / 5)
    spec.compiler.degree = False
    spec.geom("floor").size = (0.72, 0.91, 0.05)
    spec.geom("floor").rgba = (0.58, 0.48, 0.34, 1)
    for joint in spec.joints:
        base = joint.name.startswith("hand/root")
        limit = 100 if base else 50
        if joint.name.split("/")[-1] in {f"{digit}_q2" for digit in FLOWER.digits}:
            joint.range = (0, 2.6586)
        if not base:
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
            joint.armature = 0.1  # kp dt^2: the 50 N m drives no longer fling the 5 g links at 500 rad/s
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range,
            forcerange=(-limit, limit),
        )
        actuator.set_to_position(kp=1000, kv=100)
    for digit in ("thumb", *FLOWER.digits):
        for geom in spec.body(f"hand/{digit}_L2").geoms:
            geom.friction[0] = 1.5

    vase = spec.worldbody.add_body(name="vase", pos=(-0.25, -0.20, 0))
    vase.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.042, 0.004, 0), pos=(0, 0, 0.004), rgba=(0.1, 0.48, 0.47, 1)
    )
    for i in range(14):
        yaw = i * math.tau / 14
        c, s = math.cos(yaw / 2), math.sin(yaw / 2)
        for radius, z, height in ((0.043, 0.054, 0.052), (0.041, 0.128, 0.025), (0.035, 0.177, 0.024)):
            vase.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.004, radius * 0.246, height),
                pos=(radius * math.cos(yaw), radius * math.sin(yaw), z),
                quat=(c, 0, 0, s),
                rgba=(0.1, 0.48, 0.47, 1),
            )
    flower = spec.worldbody.add_body(name="flower", pos=FLOWER.home[:3], quat=FLOWER.home[3:])
    flower.add_freejoint(name="flower")
    flower.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=(0, 0, -0.251, 0, 0, 0.067),
        size=(0.0037, 0, 0),
        density=200,
        friction=(1, 0.008, 0.0005),
        rgba=(0.22, 0.51, 0.15, 1),
    )
    flower.add_geom(
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=(0.018, 0.021, 0.035),
        pos=(0, 0, 0.072),
        density=200,
        friction=(1, 0.008, 0.0005),
        rgba=(0.88, 0.29, 0.55, 1),
    )
    if pixels:
        spec.worldbody.add_camera(
            name="table",
            pos=(0.15, 0, 0.45),
            xyaxes=(0, 1, 0, -0.624695, 0, 0.780869),
            fovy=90,
        )
    spec.add_key(name="home", qpos=[0.0] * 16 + list(FLOWER.home), ctrl=[0.0] * 16)
    return Scene(spec, torch_stream=True, key="home", nconmax=96, njmax=1280)  # entities "hand" and "flower"


def randomize_flower(env: Env, mask: torch.Tensor):
    """Return the flower to its initial orientation and offset its position by at most five centimeters."""
    flower = env.sim.entity("flower")
    T_world_flower = flower.data.default_root_state[:7].expand(env.num_envs, -1).clone()
    T_world_flower[:, :3] += (torch.rand_like(T_world_flower[:, :3]) - 0.5) * 0.10
    flower.write_root_link_pose_to_sim(T_world_flower, mask)


class Insertion(Component):
    """The hand's command and joint orders, and the vase's goal volume."""

    def __init__(self, env: Env):
        mjm, data = env.sim.mjm, env.sim.data.torch.qpos
        joints = [name.removeprefix("hand/") for name in env.sim.entity("hand").joint_names]
        order = (
            *FLOWER.translation,
            *FLOWER.rotation,
            "thumb_q1",
            *(f"{d}_q1" for d in FLOWER.digits),
            "thumb_q2",
            *(f"{d}_q2" for d in FLOWER.digits),
        )
        self.joints = tuple(joints.index(name) for name in order)
        """The observed joints among the hand's, base first, then the proximal and the distal finger joints."""
        self.drives = tuple(mjm.actuator("hand/" + name).id for name in FLOWER.commands)
        self.distal = tuple(mjm.actuator(f"hand/{d}_q2").id for d in FLOWER.digits)
        self.low, self.high = data.new_tensor(FLOWER.low), data.new_tensor(FLOWER.high)
        """The goal volume's corners (m)."""

    def control(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Send the requested positions and the corresponding distal finger targets."""
        target = env.sim.data.torch.ctrl.new_empty((env.num_envs, 16))
        target[:, self.drives] = action
        target[:, self.distal] = 1.05851325 * action[:, 6:10] + 0.72349796
        return target

    def state(self, env: Env) -> torch.Tensor:
        """Observe the sixteen joint positions followed by their velocities."""
        data = env.sim.entity("hand").data
        return torch.cat((data.joint_pos[:, self.joints], data.joint_vel[:, self.joints]), dim=1)

    def distance(self, env: Env) -> torch.Tensor:
        """Distance from the flower's origin to the nearest point in the target volume."""
        xyz = env.sim.entity("flower").data.root_link_pos_w
        return (xyz - xyz.clamp(self.low, self.high)).norm(dim=1)

    def success(self, env: Env) -> torch.Tensor:
        """The flower lies within the goal volume."""
        return self.distance(env) == 0

    def reward(self, env: Env) -> torch.Tensor:
        """Exponentially decay as the flower moves away from the goal volume."""
        return torch.exp(-5 * self.distance(env))


def camera_rgb(env: Env) -> torch.Tensor:
    """The table camera's RGB image in channels-first order."""
    return mdp.rgb(env).permute(0, 3, 1, 2).float().div_(255)


ABILITY_INSERT_FLOWER = EnvConfig(
    num_envs=1024,
    dt=FLOWER.dt,
    scene=build_scene,
    devices={"hand": AbilityDriver},
    actions=Action(Insertion.control, device="hand"),
    observations={"policy": [Observation(Insertion.state)]},
    rewards={"distance": Reward(Insertion.reward, weight=1 / FLOWER.dt)},
    terminations={"success": Termination(Insertion.success), "timeout": Termination.after_steps(300)},
    components={"insertion": Insertion},
    resets={"scene": Reset(mdp.reset_sim), "flower": Reset(randomize_flower)},
)

ABILITY_INSERT_FLOWER_RGB = replace(
    ABILITY_INSERT_FLOWER,
    scene=Build(build_scene, pixels=True),
    cameras={"camera": RenderConfig("table")},
    observations={**ABILITY_INSERT_FLOWER.observations, "camera": [Observation(camera_rgb)]},
)


__all__ = ["ABILITY_INSERT_FLOWER", "ABILITY_INSERT_FLOWER_RGB"]
