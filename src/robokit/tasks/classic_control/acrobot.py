"""Acrobot swing-up."""

from dataclasses import replace
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


def build_spec() -> MjSpec:
    """Construct the acrobot scene."""
    spec = mjcf_scene.procedural_spec("acrobot", 0.01, disabled=("constraint",), energy=True, rk4=True)
    defaults = mjcf_scene.main_defaults(spec)
    mjcf_scene.joint_dynamics(defaults, damping=0.05)
    defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    defaults.geom.mass = 1
    world = spec.worldbody
    world.add_light(name="light", pos=(0, 0, 6))
    world.add_geom(name="floor", size=(3, 3, 0.2), type=mjtGeom.mjGEOM_PLANE, material="grid")
    world.add_site(name="target", type=mjtGeom.mjGEOM_SPHERE, pos=(0, 0, 4), material="target", group=3).size[:1] = 0.2
    world.add_camera(name="fixed", pos=(0, -6, 2), zaxis=(0, -1, 0))
    world.add_camera(name="lookat", mode=mjtCamLight.mjCAMLIGHT_TARGETBODYCOM, targetbody="upper_arm", pos=(0, -2, 3))
    upper_arm = world.add_body(name="upper_arm", pos=(0, 0, 2))
    upper_arm.add_joint(name="shoulder", type=mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
    upper_arm.add_geom(
        name="upper_arm_decoration",
        material="decoration",
        type=mjtGeom.mjGEOM_CYLINDER,
        fromto=(0, -0.06, 0, 0, 0.06, 0),
        size=(0.051, 0, 0),
        mass=0,
    )
    upper_arm.add_geom(name="upper_arm", fromto=(0, 0, 0, 0, 0, 1), size=(0.05, 0, 0), material="self")
    lower_arm = upper_arm.add_body(name="lower_arm", pos=(0, 0, 1))
    lower_arm.add_joint(name="elbow", type=mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
    lower_arm.add_geom(name="lower_arm", fromto=(0, 0, 0, 0, 0, 1), size=(0.049, 0, 0), material="self")
    lower_arm.add_site(name="tip", pos=(0, 0, 1)).size[:1] = 0.01
    mjcf_scene.motor(spec, "elbow", "elbow", gear=2, limits=(-1, 1))
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the acrobot simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env) -> torch.Tensor:
    """The arms' orientations and the joint velocities."""
    data = env.sim.data.torch
    link = quaternion_to_matrix(data.xquat)[:, 1:, :, 2]  # the upper and lower arms: every body but the world
    return mdp.pack_observation(env.sim.nworld, link[:, :, 0], link[:, :, 2], data.qvel)


def reward(env: Env, sparse: bool = False) -> torch.Tensor:
    """The tip in the target (`sparse`), or a Gaussian of its distance outside it."""
    site, mjm = env.sim.data.torch.site_xpos, env.sim.mjm
    target_id = mjm.site("target").id
    distance = (site[:, target_id] - site[:, mjm.site("tip").id]).norm(dim=-1)
    outside = (distance - mjm.site_size[target_id, 0]).clamp_min(0)
    return (outside == 0 if sparse else mdp.gaussian(outside, 1.0)).float()


SWINGUP = EnvConfig(
    num_envs=4096,
    dt=0.01,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, positions=mdp.uniform_angles)},
    rewards={"task": Reward(reward, weight=1 / 0.01)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
SWINGUP_SPARSE = replace(SWINGUP, rewards={"task": Reward(reward, weight=1 / 0.01, sparse=True)})
