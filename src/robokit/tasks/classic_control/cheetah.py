"""Cheetah running."""

from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene


def build_spec() -> MjSpec:
    """Construct the cheetah scene."""
    spec = mjcf_scene.procedural_spec("cheetah", 0.01, center=(0, 0, 0.7), extent=2, total_mass=14)
    defaults = mjcf_scene.main_defaults(spec)
    cheetah_defaults = spec.add_default("cheetah", defaults)
    cheetah_defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    mjcf_scene.joint_dynamics(cheetah_defaults, damping=0.01)
    cheetah_defaults.joint.armature = 0.1
    mjcf_scene.joint_dynamics(cheetah_defaults, stiffness=8)
    cheetah_defaults.joint.type = mjtJoint.mjJNT_HINGE
    cheetah_defaults.joint.axis[:3] = (0, 1, 0)
    cheetah_defaults.geom.contype = 1
    cheetah_defaults.geom.conaffinity = 1
    cheetah_defaults.geom.condim = 3
    cheetah_defaults.geom.friction[:3] = (0.4, 0.1, 0.1)
    cheetah_defaults.geom.material = "self"
    free_defaults = spec.add_default("free", defaults)
    free_defaults.joint.limited = mjtLimited.mjLIMITED_FALSE
    mjcf_scene.joint_dynamics(free_defaults, damping=0)
    free_defaults.joint.armature = 0
    mjcf_scene.joint_dynamics(free_defaults, stiffness=0)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    world = spec.worldbody
    world.add_geom(
        name="ground", type=mjtGeom.mjGEOM_PLANE, conaffinity=1, pos=(98, 0, 0), size=(100, 0.8, 0.5), material="grid"
    )
    torso = world.add_body(name="torso", pos=(0, 0, 0.7), childclass="cheetah")
    torso.add_light(default=cheetah_defaults, name="light", pos=(0, 0, 2), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM)
    torso.add_camera(
        default=cheetah_defaults,
        name="side",
        pos=(0, -3, 0),
        quat=(0.707, 0.707, 0, 0),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    torso.add_camera(
        default=cheetah_defaults,
        name="back",
        pos=(-1.8, -1.3, 0.8),
        xyaxes=(0.45, -0.9, 0, 0.3, 0.15, 0.94),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    torso.add_joint(default=free_defaults, name="rootx", type=mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0))
    torso.add_joint(default=free_defaults, name="rootz", type=mjtJoint.mjJNT_SLIDE, axis=(0, 0, 1))
    torso.add_joint(default=free_defaults, name="rooty", type=mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
    torso.add_geom(
        default=cheetah_defaults,
        name="torso",
        type=mjtGeom.mjGEOM_CAPSULE,
        fromto=(-0.5, 0, 0, 0.5, 0, 0),
        size=(0.046, 0, 0),
    )
    torso.add_geom(
        default=cheetah_defaults,
        name="head",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0.6, 0, 0.1),
        euler=(0, 50, 0),
        size=(0.046, 0.15, 0),
    )
    bthigh = torso.add_body(name="bthigh", pos=(-0.5, 0, 0))
    bthigh.add_joint(default=cheetah_defaults, name="bthigh", range=(-30, 60), stiffness=240, damping=6)
    bthigh.add_geom(
        default=cheetah_defaults,
        name="bthigh",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0.1, 0, -0.13),
        euler=(0, -218, 0),
        size=(0.046, 0.145, 0),
    )
    bshin = bthigh.add_body(name="bshin", pos=(0.16, 0, -0.25))
    bshin.add_joint(default=cheetah_defaults, name="bshin", range=(-50, 50), stiffness=180, damping=4.5)
    bshin.add_geom(
        default=cheetah_defaults,
        name="bshin",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(-0.14, 0, -0.07),
        euler=(0, -116, 0),
        size=(0.046, 0.15, 0),
    )
    bfoot = bshin.add_body(name="bfoot", pos=(-0.28, 0, -0.14))
    bfoot.add_joint(default=cheetah_defaults, name="bfoot", range=(-230, 50), stiffness=120, damping=3)
    bfoot.add_geom(
        default=cheetah_defaults,
        name="bfoot",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0.03, 0, -0.097),
        euler=(0, -15, 0),
        size=(0.046, 0.094, 0),
    )
    fthigh = torso.add_body(name="fthigh", pos=(0.5, 0, 0))
    fthigh.add_joint(default=cheetah_defaults, name="fthigh", range=(-57, 0.4), stiffness=180, damping=4.5)
    fthigh.add_geom(
        default=cheetah_defaults,
        name="fthigh",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(-0.07, 0, -0.12),
        euler=(0, 30, 0),
        size=(0.046, 0.133, 0),
    )
    fshin = fthigh.add_body(name="fshin", pos=(-0.14, 0, -0.24))
    fshin.add_joint(default=cheetah_defaults, name="fshin", range=(-70, 50), stiffness=120, damping=3)
    fshin.add_geom(
        default=cheetah_defaults,
        name="fshin",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0.065, 0, -0.09),
        euler=(0, -34, 0),
        size=(0.046, 0.106, 0),
    )
    ffoot = fshin.add_body(name="ffoot", pos=(0.13, 0, -0.18))
    ffoot.add_joint(default=cheetah_defaults, name="ffoot", range=(-28, 28), stiffness=60, damping=1.5)
    ffoot.add_geom(
        default=cheetah_defaults,
        name="ffoot",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0.045, 0, -0.07),
        euler=(0, -34, 0),
        size=(0.046, 0.07, 0),
    )
    mjcf_scene.motor(spec, "bthigh", "bthigh", gear=120)
    mjcf_scene.motor(spec, "bshin", "bshin", gear=90)
    mjcf_scene.motor(spec, "bfoot", "bfoot", gear=60)
    mjcf_scene.motor(spec, "fthigh", "fthigh", gear=90)
    mjcf_scene.motor(spec, "fshin", "fshin", gear=60)
    mjcf_scene.motor(spec, "ffoot", "ffoot", gear=30)
    spec.add_sensor(
        name="torso_subtreelinvel", type=mjtSensor.mjSENS_SUBTREELINVEL, objtype=mjtObj.mjOBJ_BODY, objname="torso"
    )
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the cheetah simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


def observation(env: Env) -> torch.Tensor:
    """The joint positions but the forward one, and the joint velocities."""
    data = env.sim.data.torch
    return mdp.pack_observation(env.sim.nworld, data.qpos[:, 1:], data.qvel)


def reward(env: Env) -> torch.Tensor:
    """The torso's forward speed over 10 m/s, clamped to [0, 1]."""
    return (env.sim.get_sensor("torso_subtreelinvel")[:, 0] / 10).clamp(0, 1).float()


RUN = EnvConfig(
    num_envs=4096,
    dt=0.01,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, unlimited_hinges=False, settle_steps=200)},
    rewards={"task": Reward(reward, weight=1 / 0.01)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
