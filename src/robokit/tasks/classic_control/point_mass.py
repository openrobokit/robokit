"""Planar point-mass navigation."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

import torch
from mujoco import MjSpec, mjtGeom, mjtJoint, mjtLimited  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene


if TYPE_CHECKING:
    from robokit.sim import Sim


def build_spec() -> MjSpec:
    """Construct the point mass scene."""
    spec = mjcf_scene.procedural_spec("planar point mass", 0.02, disabled=("contact",))
    defaults = mjcf_scene.main_defaults(spec)
    defaults.joint.type = mjtJoint.mjJNT_HINGE
    defaults.joint.axis[:3] = (0, 0, 1)
    defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    defaults.joint.range[:2] = (-0.29, 0.29)
    mjcf_scene.joint_dynamics(defaults, damping=1)
    defaults.actuator.gear[:1] = 0.1
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    world = spec.worldbody
    world.add_light(name="light", pos=(0, 0, 1))
    world.add_camera(name="fixed", pos=(0, 0, 0.75), quat=(1, 0, 0, 0))
    world.add_geom(name="ground", type=mjtGeom.mjGEOM_PLANE, pos=(0, 0, 0), size=(0.3, 0.3, 0.1), material="grid")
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
    pointmass = world.add_body(name="pointmass", pos=(0, 0, 0.01))
    pointmass.add_camera(name="cam0", pos=(0, -0.3, 0.3), xyaxes=(1, 0, 0, 0, 0.7, 0.7))
    pointmass.add_joint(name="root_x", type=mjtJoint.mjJNT_SLIDE, pos=(0, 0, 0), axis=(1, 0, 0))
    pointmass.add_joint(name="root_y", type=mjtJoint.mjJNT_SLIDE, pos=(0, 0, 0), axis=(0, 1, 0))
    pointmass.add_geom(name="pointmass", type=mjtGeom.mjGEOM_SPHERE, size=(0.01, 0, 0), material="self", mass=0.3)
    world.add_geom(name="target", pos=(0, 0, 0.01), material="target", type=mjtGeom.mjGEOM_SPHERE, size=(0.015, 0, 0))
    t1_tendon = spec.add_tendon(name="t1")
    t1_tendon.wrap_joint("root_x", 1)
    t1_tendon.wrap_joint("root_y", 0)
    t2_tendon = spec.add_tendon(name="t2")
    t2_tendon.wrap_joint("root_x", 0)
    t2_tendon.wrap_joint("root_y", 1)
    mjcf_scene.motor(spec, "t1", "t1", tendon=True)
    mjcf_scene.motor(spec, "t2", "t2", tendon=True)
    return spec


def observation(env: Env) -> torch.Tensor:
    """The joint positions and velocities."""
    data = env.sim.data.torch
    return mdp.pack_observation(env.sim.nworld, data.qpos, data.qvel)


def reward(env: Env) -> torch.Tensor:
    """A Gaussian of the point mass's distance outside the target, times a small-control score."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    target_id = mjm.geom("target").id
    radius = mjm.geom_size[target_id, 0]
    distance = (data.geom_xpos[:, target_id] - data.geom_xpos[:, mjm.geom("pointmass").id]).norm(dim=-1)
    control = (4 + (1 - data.ctrl.square()).clamp_min(0).mean(dim=1)) / 5
    return (mdp.gaussian((distance - radius).clamp_min(0), radius) * control).float()


def _directions(q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    kw = {"device": q.device, "dtype": q.dtype, "generator": rng}
    angle = 2 * math.pi * torch.rand(len(q), **kw)
    limit = math.acos(0.9)
    offset = limit + (math.pi - 2 * limit) * torch.rand(len(q), **kw)
    second = angle + offset + math.pi * (torch.rand(len(q), **kw) < 0.5)
    return torch.stack((torch.stack((angle.cos(), angle.sin()), -1), torch.stack((second.cos(), second.sin()), -1)), 1)


class Directions(Component):
    """Each world's two actuator directions `(num_envs, 2, 2)`, drawn at its reset (`HARD`)."""

    def __init__(self, env: Env):
        self.gains = env.sim.data.torch.qpos.new_empty((env.sim.nworld, 2, 2))

    def apply(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action, and on a model the worlds share each world's force correction for its directions."""
        if not env.sim.model_is_live:
            mixed = torch.bmm(action.unsqueeze(1), self.gains).squeeze(1)
            env.sim.data.torch.qfrc_applied.copy_(0.1 * (mixed - action))
        return action


def _reset_directions(
    env: Env, sim: "Sim", ids: torch.Tensor, q: torch.Tensor, _targets: Any, rng: Optional[torch.Generator]
):
    gains = _directions(q, rng)
    env.component(Directions).gains[ids] = gains
    if sim.model_is_live:
        sim.mjm.wrap_prm[:] = gains.flatten().numpy()


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the point mass simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


EASY = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": mdp.SampleJointState},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
HARD = replace(
    EASY,
    actions=Action(Directions.apply, device="motors", clip=1.0),
    components={"directions": Directions, "joints": Use(mdp.SampleJointState, randomize=_reset_directions)},
)
