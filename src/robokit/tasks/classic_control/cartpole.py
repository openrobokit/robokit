"""Cartpole: a cart balances or swings up one to three poles; a lighter one is `cartpole_swingup`."""

import math
from dataclasses import replace
from typing import Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


def build_spec(poles: int) -> MjSpec:
    """Construct the cartpole scene with `poles` poles."""
    spec = mjcf_scene.procedural_spec("cart-pole", 0.01, disabled=("contact",), energy=True, rk4=True)
    defaults = mjcf_scene.main_defaults(spec)
    pole_defaults = spec.add_default("pole", defaults)
    pole_defaults.joint.type = mjtJoint.mjJNT_HINGE
    pole_defaults.joint.axis[:3] = (0, 1, 0)
    mjcf_scene.joint_dynamics(pole_defaults, damping=2e-06)
    pole_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    pole_defaults.geom.fromto[:6] = (0, 0, 0, 0, 0, 1)
    pole_defaults.geom.size[:1] = 0.045
    pole_defaults.geom.material = "self"
    pole_defaults.geom.mass = 0.1
    world = spec.worldbody
    world.add_light(name="light", pos=(0, 0, 6))
    world.add_camera(name="fixed", pos=(0, (-4, -5, -7)[poles - 1], 1), zaxis=(0, -1, 0))
    world.add_camera(
        name="lookatcart",
        mode=mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="cart",
        pos=(0, (-2, -4, -6)[poles - 1], 2),
    )
    world.add_geom(
        name="floor",
        pos=(0, 0, (-0.05, -1.05, -2.05)[poles - 1]),
        size=(4, 4, 0.2),
        type=mjtGeom.mjGEOM_PLANE,
        material="grid",
    )
    world.add_geom(
        name="rail1",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0, 0.07, 1),
        zaxis=(1, 0, 0),
        size=(0.02, 2, 0),
        material="decoration",
    )
    world.add_geom(
        name="rail2",
        type=mjtGeom.mjGEOM_CAPSULE,
        pos=(0, -0.07, 1),
        zaxis=(1, 0, 0),
        size=(0.02, 2, 0),
        material="decoration",
    )
    cart = world.add_body(name="cart", pos=(0, 0, 1))
    cart.add_joint(
        name="slider",
        type=mjtJoint.mjJNT_SLIDE,
        limited=mjtLimited.mjLIMITED_TRUE,
        axis=(1, 0, 0),
        range=(-1.8, 1.8),
        solref_limit=(0.08, 1),
        damping=0.0005,
    )
    cart.add_geom(name="cart", type=mjtGeom.mjGEOM_BOX, size=(0.2, 0.15, 0.1), material="self", mass=1)
    link = cart
    for index in range(1, poles + 1):
        link = link.add_body(name=f"pole_{index}", pos=(0, 0, int(index > 1)), childclass="pole")
        link.add_joint(default=pole_defaults, name=f"hinge_{index}")
        link.add_geom(default=pole_defaults, name=f"pole_{index}")
    mjcf_scene.motor(spec, "slide", "slider", gear=10, limits=(-1, 1))
    return spec


def build_scene(*, poles: int = 1, device: Optional[str] = None) -> Scene:
    """Build the cartpole simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec(poles))
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env) -> torch.Tensor:
    """The cart position, the poles' orientations, and the joint velocities."""
    data = env.sim.data.torch
    mat = quaternion_to_matrix(data.xquat)
    orientations = torch.stack((mat[:, 2:, 2, 2], mat[:, 2:, 0, 2]), dim=-1)
    return mdp.pack_observation(env.sim.nworld, data.qpos[:, :1], orientations, data.qvel)


def reward(env: Env, sparse: bool = False) -> torch.Tensor:
    """Upright x centered x slow x small control, or (`sparse`) 1 with the poles upright and the cart centered."""
    data = env.sim.data.torch
    q, v = data.qpos, data.qvel
    cosines = quaternion_to_matrix(data.xquat)[:, 2:, 2, 2]
    if sparse:
        return ((q[:, 0].abs() <= 0.25) & (cosines.min(dim=1).values >= 0.995)).float()
    upright = (1 + cosines.mean(dim=1)) / 2
    centered = (1 + mdp.gaussian(q[:, 0], 2)) / 2
    slow = (1 + mdp.gaussian(v[:, 1:], 5).min(dim=1).values) / 2
    control = (4 + (1 - data.ctrl[:, 0].square()).clamp_min(0)) / 5
    return (upright * centered * slow * control).float()


def balance_positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """The cart near the center and the poles near upright."""
    q[:, 0].uniform_(-0.1, 0.1, generator=rng)
    q[:, 1:].uniform_(-0.034, 0.034, generator=rng)
    return q


def swingup_positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """The cart near the center and the first pole near hanging down."""
    q.normal_(std=0.1, generator=rng)
    q[:, :2] *= 0.1
    q[:, 1] += math.pi
    return q


BALANCE = EnvConfig(
    num_envs=4096,
    dt=0.01,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, positions=balance_positions, velocity=0.01)},
    rewards={"task": Reward(reward, weight=1 / 0.01)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
BALANCE_SPARSE = replace(BALANCE, rewards={"task": Reward(reward, weight=1 / 0.01, sparse=True)})
SWINGUP = replace(BALANCE, components={"joints": Use(mdp.SampleJointState, positions=swingup_positions, velocity=0.01)})
SWINGUP_SPARSE = replace(SWINGUP, rewards={"task": Reward(reward, weight=1 / 0.01, sparse=True)})
TWO_POLES = replace(SWINGUP, scene=Build(build_scene, poles=2))
THREE_POLES = replace(SWINGUP, scene=Build(build_scene, poles=3))
