"""Reach a planar target."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene


if TYPE_CHECKING:
    from robokit.sim import Sim


def build_spec() -> MjSpec:
    """Construct the reacher scene."""
    spec = mjcf_scene.procedural_spec("two-link planar reacher", 0.02, disabled=("contact",))
    defaults = mjcf_scene.main_defaults(spec)
    defaults.joint.type = mjtJoint.mjJNT_HINGE
    defaults.joint.axis[:3] = (0, 0, 1)
    mjcf_scene.joint_dynamics(defaults, damping=0.01)
    defaults.actuator.gear[:1] = 0.05
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    world = spec.worldbody
    world.add_light(name="light", pos=(0, 0, 1))
    world.add_camera(name="fixed", pos=(0, 0, 0.75), quat=(1, 0, 0, 0))
    world.add_geom(name="ground", type=mjtGeom.mjGEOM_PLANE, pos=(0, 0, 0), size=(0.3, 0.3, 10), material="grid")
    world.add_geom(
        name="wall_x",
        type=mjtGeom.mjGEOM_PLANE,
        pos=(-0.3, 0, 0.02),
        zaxis=(1, 0, 0),
        size=(0.02, 0.3, 0.02),
        material="decoration",
    )
    world.add_geom(
        name="wall_y",
        type=mjtGeom.mjGEOM_PLANE,
        pos=(0, -0.3, 0.02),
        zaxis=(0, 1, 0),
        size=(0.3, 0.02, 0.02),
        material="decoration",
    )
    world.add_geom(
        name="wall_neg_x",
        type=mjtGeom.mjGEOM_PLANE,
        pos=(0.3, 0, 0.02),
        zaxis=(-1, 0, 0),
        size=(0.02, 0.3, 0.02),
        material="decoration",
    )
    world.add_geom(
        name="wall_neg_y",
        type=mjtGeom.mjGEOM_PLANE,
        pos=(0, 0.3, 0.02),
        zaxis=(0, -1, 0),
        size=(0.3, 0.02, 0.02),
        material="decoration",
    )
    world.add_geom(
        name="root",
        type=mjtGeom.mjGEOM_CYLINDER,
        fromto=(0, 0, 0, 0, 0, 0.02),
        size=(0.011, 0, 0),
        material="decoration",
    )
    arm = world.add_body(name="arm", pos=(0, 0, 0.01))
    arm.add_geom(
        name="arm", type=mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, 0.12, 0, 0), size=(0.01, 0, 0), material="self"
    )
    arm.add_joint(name="shoulder")
    hand = arm.add_body(name="hand", pos=(0.12, 0, 0))
    hand.add_geom(
        name="hand", type=mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, 0.1, 0, 0), size=(0.01, 0, 0), material="self"
    )
    hand.add_joint(name="wrist", limited=mjtLimited.mjLIMITED_TRUE, range=(-160, 160))
    finger = hand.add_body(name="finger", pos=(0.12, 0, 0))
    finger.add_camera(name="hand", pos=(0, 0, 0.2), mode=mjtCamLight.mjCAMLIGHT_TRACK)
    finger.add_geom(name="finger", type=mjtGeom.mjGEOM_SPHERE, size=(0.01, 0, 0), material="effector")
    world.add_geom(name="target", pos=(0, 0, 0.01), material="target", type=mjtGeom.mjGEOM_SPHERE, size=(0.05, 0, 0))
    mjcf_scene.motor(spec, "shoulder", "shoulder")
    mjcf_scene.motor(spec, "wrist", "wrist")
    return spec


def _target(
    _env: Env,
    _sim: "Sim",
    _ids: torch.Tensor,
    q: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    rng: Optional[torch.Generator],
):
    kw = {"device": q.device, "dtype": q.dtype, "generator": rng}
    angle = 2 * math.pi * torch.rand(len(q), **kw)
    radius = 0.05 + 0.15 * torch.rand(len(q), **kw)
    targets["geom_pos"][: len(q), 0] = radius * angle.sin()
    targets["geom_pos"][: len(q), 1] = radius * angle.cos()


def build_scene(*, device: Optional[str] = None, target_size: float = 0.05) -> Scene:
    """Build the reacher simulation for the selected physics backend, its target `target_size` in radius."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    model.geom("target").size[0] = target_size
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env) -> torch.Tensor:
    """The joint positions, the target from the fingertip, and the joint velocities."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    target = (data.geom_xpos[:, mjm.geom("target").id] - data.geom_xpos[:, mjm.geom("finger").id])[:, :2]
    return mdp.pack_observation(env.sim.nworld, data.qpos, target, data.qvel)


def reward(env: Env) -> torch.Tensor:
    """1 with the fingertip touching the target."""
    geom, target_id, finger_id = (
        env.sim.data.torch.geom_xpos,
        env.sim.mjm.geom("target").id,
        env.sim.mjm.geom("finger").id,
    )
    target = (geom[:, target_id] - geom[:, finger_id])[:, :2]
    return (target.norm(dim=-1) <= env.sim.mjm.geom_size[[target_id, finger_id], 0].sum()).float()


EASY = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, randomize=_target, targets=(("geom_pos", "target"),))},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
HARD = replace(EASY, scene=Build(build_scene, target_size=0.015))
