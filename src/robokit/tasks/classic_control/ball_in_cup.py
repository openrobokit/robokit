"""Catch a ball with a cup."""

from typing import Optional

import torch
from mujoco import MjSpec, mjtGeom, mjtJoint, mjtLimited  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene


def build_spec() -> MjSpec:
    """Construct the ball in cup scene."""
    spec = mjcf_scene.procedural_spec("ball in cup", 0.002)
    defaults = mjcf_scene.main_defaults(spec)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.gear[:1] = 5
    cup_defaults = spec.add_default("cup", defaults)
    cup_defaults.joint.type = mjtJoint.mjJNT_SLIDE
    mjcf_scene.joint_dynamics(cup_defaults, damping=3, stiffness=20)
    cup_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    cup_defaults.geom.size[:1] = 0.008
    cup_defaults.geom.material = "self"
    world = spec.worldbody
    mjcf_scene.directional_light(
        world,
        name="light",
        diffuse=(0.6, 0.6, 0.6),
        pos=(0, 0, 2),
        specular=(0.3, 0.3, 0.3),
    )
    world.add_geom(name="ground", type=mjtGeom.mjGEOM_PLANE, pos=(0, 0, 0), size=(0.6, 0.2, 10), material="grid")
    world.add_camera(name="cam0", pos=(0, -1, 0.8), xyaxes=(1, 0, 0, 0, 1, 2))
    world.add_camera(name="cam1", pos=(0, -1, 0.4), xyaxes=(1, 0, 0, 0, 0, 1))
    cup = world.add_body(name="cup", pos=(0, 0, 0.6), childclass="cup")
    cup.add_joint(default=cup_defaults, name="cup_x", axis=(1, 0, 0))
    cup.add_joint(default=cup_defaults, name="cup_z", axis=(0, 0, 1))
    cup.add_geom(default=cup_defaults, name="cup_part_0", fromto=(-0.05, 0, 0, -0.05, 0, -0.075))
    cup.add_geom(default=cup_defaults, name="cup_part_1", fromto=(-0.05, 0, -0.075, -0.025, 0, -0.1))
    cup.add_geom(default=cup_defaults, name="cup_part_2", fromto=(-0.025, 0, -0.1, 0.025, 0, -0.1))
    cup.add_geom(default=cup_defaults, name="cup_part_3", fromto=(0.025, 0, -0.1, 0.05, 0, -0.075))
    cup.add_geom(default=cup_defaults, name="cup_part_4", fromto=(0.05, 0, -0.075, 0.05, 0, 0))
    cup.add_site(default=cup_defaults, name="cup", pos=(0, 0, -0.108)).size[:1] = 0.005
    cup.add_site(
        default=cup_defaults,
        name="target",
        type=mjtGeom.mjGEOM_BOX,
        pos=(0, 0, -0.05),
        size=(0.05, 0.006, 0.05),
        group=4,
    )
    ball = world.add_body(name="ball", pos=(0, 0, 0.2))
    ball.add_joint(name="ball_x", type=mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0))
    ball.add_joint(name="ball_z", type=mjtJoint.mjJNT_SLIDE, axis=(0, 0, 1))
    ball.add_geom(name="ball", type=mjtGeom.mjGEOM_SPHERE, size=(0.025, 0, 0), material="effector")
    ball.add_site(name="ball").size[:1] = 0.005
    string_tendon = spec.add_tendon(name="string", limited=mjtLimited.mjLIMITED_TRUE, range=(0, 0.3), width=0.003)
    string_tendon.wrap_site("ball")
    string_tendon.wrap_site("cup")
    mjcf_scene.motor(spec, "x", "cup_x")
    mjcf_scene.motor(spec, "z", "cup_z")
    return spec


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    q[:, 2].uniform_(-0.2, 0.2, generator=rng)
    q[:, 3].uniform_(0.2, 0.5, generator=rng)
    return q


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the ball in cup simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env) -> torch.Tensor:
    """The joint positions and velocities."""
    data = env.sim.data.torch
    return mdp.pack_observation(env.sim.nworld, data.qpos, data.qvel)


def reward(env: Env) -> torch.Tensor:
    """1 with the ball in the cup."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    target = mjm.site("target")
    x, z = (target.size[[0, 2]] - mjm.geom("ball").size[0]).tolist()  # how far the ball may be from the target
    offset = (data.site_xpos[:, target.id] - data.xpos[:, mjm.body("ball").id]).abs()
    return ((offset[:, 0] < x) & (offset[:, 2] < z)).float()


CATCH = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, positions=_positions, reject_contacts=True)},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
