"""Pendulum swing-up."""

from math import cos, radians
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


def build_spec() -> MjSpec:
    """Construct the pendulum scene."""
    spec = mjcf_scene.procedural_spec("pendulum", 0.02, disabled=("contact",), energy=True)
    world = spec.worldbody
    world.add_light(name="light", pos=(0, 0, 2))
    world.add_geom(name="floor", size=(2, 2, 0.2), type=mjtGeom.mjGEOM_PLANE, material="grid")
    world.add_camera(name="fixed", pos=(0, -1.5, 2), xyaxes=(1, 0, 0, 0, 1, 1))
    world.add_camera(name="lookat", mode=mjtCamLight.mjCAMLIGHT_TARGETBODYCOM, targetbody="pole", pos=(0, -2, 1))
    pole = world.add_body(name="pole", pos=(0, 0, 0.6))
    pole.add_joint(name="hinge", type=mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), damping=0.1)
    pole.add_geom(
        name="base",
        material="decoration",
        type=mjtGeom.mjGEOM_CYLINDER,
        fromto=(0, -0.03, 0, 0, 0.03, 0),
        size=(0.021, 0, 0),
        mass=0,
    )
    pole.add_geom(
        name="pole",
        material="self",
        type=mjtGeom.mjGEOM_CAPSULE,
        fromto=(0, 0, 0, 0, 0, 0.5),
        size=(0.02, 0, 0),
        mass=0,
    )
    pole.add_geom(
        name="mass", material="effector", type=mjtGeom.mjGEOM_SPHERE, pos=(0, 0, 0.5), size=(0.05, 0, 0), mass=1
    )
    mjcf_scene.motor(spec, "torque", "hinge", gear=1, limits=(-1, 1))
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the pendulum simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env) -> torch.Tensor:
    """The pole's orientation and the joint velocity."""
    data = env.sim.data.torch
    z = quaternion_to_matrix(data.xquat)[:, env.sim.mjm.body("pole").id, :, 2]  # the pole's z axis
    return mdp.pack_observation(env.sim.nworld, z[:, 2], z[:, 0], data.qvel)


def reward(env: Env) -> torch.Tensor:
    """1 with the pole within 8 degrees of upright."""
    upright = quaternion_to_matrix(env.sim.data.torch.xquat)[:, env.sim.mjm.body("pole").id, 2, 2]
    return (upright >= cos(radians(8))).float()


SWINGUP = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, positions=mdp.uniform_angles)},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
