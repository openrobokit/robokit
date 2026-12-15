"""Finger spinning and target turns."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Optional

import torch
from mujoco import MjSpec, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, build_sim, mjcf_scene


if TYPE_CHECKING:
    from robokit.sim import Sim


def build_spec() -> MjSpec:
    """Construct the finger scene."""
    spec = mjcf_scene.procedural_spec("finger", 0.01, disabled=("gravity",), elliptic=True, iterations=200)
    defaults = mjcf_scene.main_defaults(spec)
    defaults.geom.solimp[:3] = (0, 0.9, 0.01)
    defaults.geom.solref[:2] = (0.02, 1)
    defaults.joint.type = mjtJoint.mjJNT_HINGE
    defaults.joint.axis[:3] = (0, -1, 0)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    finger_defaults = spec.add_default("finger", defaults)
    mjcf_scene.joint_dynamics(finger_defaults, damping=2.5)
    finger_defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    finger_defaults.site.type = mjtGeom.mjGEOM_ELLIPSOID
    finger_defaults.site.size[:3] = (0.025, 0.03, 0.025)
    finger_defaults.site.material = "site"
    finger_defaults.site.group = 3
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
    proximal = world.add_body(name="proximal", pos=(-0.2, 0, 0.4), childclass="finger")
    proximal.add_geom(
        default=finger_defaults,
        name="proximal_decoration",
        type=mjtGeom.mjGEOM_CYLINDER,
        fromto=(0, -0.033, 0, 0, 0.033, 0),
        size=(0.034, 0, 0),
        material="decoration",
    )
    proximal.add_joint(default=finger_defaults, name="proximal", range=(-110, 110), ref=-90)
    proximal.add_geom(
        default=finger_defaults,
        name="proximal",
        type=mjtGeom.mjGEOM_CAPSULE,
        material="self",
        size=(0.03, 0, 0),
        fromto=(0, 0, 0, 0, 0, -0.17),
    )
    distal = proximal.add_body(name="distal", pos=(0, 0, -0.18), childclass="finger")
    distal.add_joint(default=finger_defaults, name="distal", range=(-110, 110))
    distal.add_geom(
        default=finger_defaults,
        name="distal",
        type=mjtGeom.mjGEOM_CAPSULE,
        size=(0.028, 0, 0),
        material="self",
        fromto=(0, 0, 0, 0, 0, -0.16),
        contype=0,
        conaffinity=0,
    )
    distal.add_geom(
        default=finger_defaults,
        name="fingertip",
        type=mjtGeom.mjGEOM_CAPSULE,
        size=(0.03, 0, 0),
        material="effector",
        fromto=(0, 0, -0.13, 0, 0, -0.161),
    )
    distal.add_site(default=finger_defaults, name="touchtop", pos=(0.01, 0, -0.17))
    distal.add_site(default=finger_defaults, name="touchbottom", pos=(-0.01, 0, -0.17))
    spinner = world.add_body(name="spinner", pos=(0.2, 0, 0.4))
    spinner.add_joint(name="hinge", frictionloss=0.1, damping=0.5)
    spinner.add_geom(name="cap1", type=mjtGeom.mjGEOM_CAPSULE, size=(0.04, 0.09, 0), material="self", pos=(0.02, 0, 0))
    spinner.add_geom(name="cap2", type=mjtGeom.mjGEOM_CAPSULE, size=(0.04, 0.09, 0), material="self", pos=(-0.02, 0, 0))
    spinner.add_site(name="tip", type=mjtGeom.mjGEOM_SPHERE, pos=(0, 0, 0.13), material="target").size[:1] = 0.02
    spinner.add_geom(
        name="spinner_decoration",
        type=mjtGeom.mjGEOM_CYLINDER,
        fromto=(0, -0.045, 0, 0, 0.045, 0),
        size=(0.02, 0, 0),
        material="decoration",
    )
    world.add_site(name="target", type=mjtGeom.mjGEOM_SPHERE, pos=(0, 0, 0.4), material="target").size[:1] = 0.03
    mjcf_scene.motor(spec, "proximal", "proximal", gear=30)
    mjcf_scene.motor(spec, "distal", "distal", gear=15)
    spec.add_sensor(name="proximal", type=mjtSensor.mjSENS_JOINTPOS, objtype=mjtObj.mjOBJ_JOINT, objname="proximal")
    spec.add_sensor(name="distal", type=mjtSensor.mjSENS_JOINTPOS, objtype=mjtObj.mjOBJ_JOINT, objname="distal")
    spec.add_sensor(
        name="proximal_velocity", type=mjtSensor.mjSENS_JOINTVEL, objtype=mjtObj.mjOBJ_JOINT, objname="proximal"
    )
    spec.add_sensor(
        name="distal_velocity", type=mjtSensor.mjSENS_JOINTVEL, objtype=mjtObj.mjOBJ_JOINT, objname="distal"
    )
    spec.add_sensor(name="hinge_velocity", type=mjtSensor.mjSENS_JOINTVEL, objtype=mjtObj.mjOBJ_JOINT, objname="hinge")
    spec.add_sensor(name="tip", objtype=mjtObj.mjOBJ_SITE, objname="tip", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(name="target", objtype=mjtObj.mjOBJ_SITE, objname="target", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(name="spinner", objtype=mjtObj.mjOBJ_XBODY, objname="spinner", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(name="touchtop", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="touchtop")
    spec.add_sensor(name="touchbottom", type=mjtSensor.mjSENS_TOUCH, objtype=mjtObj.mjOBJ_SITE, objname="touchbottom")
    spec.add_sensor(name="touchtop_pos", objtype=mjtObj.mjOBJ_SITE, objname="touchtop", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(
        name="touchbottom_pos", objtype=mjtObj.mjOBJ_SITE, objname="touchbottom", type=mjtSensor.mjSENS_FRAMEPOS
    )
    return spec


def build_scene(*, device: Optional[str] = None, target_size: Optional[float] = None) -> Scene:
    """Build the finger simulation for the selected physics backend; `target_size`: the turn tasks' (None: spin)."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    if target_size is None:
        model.site("target").rgba[3] = model.site("tip").rgba[3] = 0
        model.dof_damping[model.joint("hinge").dofadr[0]] = 0.03
    else:
        model.site("target").size[0] = target_size
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


class Circle(Component):
    """The circle about the spinner's hinge that the turn tasks' target lies on."""

    def __init__(self, env: Env):
        mjm = env.sim.mjm
        anchors = build_sim(mjm, "mujoco", 1, cpu_state=True).data.xanchor.numpy()[0]
        self.hinge = anchors[mjm.joint("hinge").id, ::2].tolist()
        """The hinge's anchor, its x and z."""
        self.radius = float(mjm.geom("cap1").size.sum())
        """The circle's radius."""


def place_target(
    env: Env,
    sim: "Sim",
    ids: torch.Tensor,
    q: torch.Tensor,
    rows: Dict[str, torch.Tensor],
    rng: Optional[torch.Generator],
):
    """Place the target at a random angle on its circle about the hinge."""
    angle = torch.rand(len(q), device=q.device, dtype=q.dtype, generator=rng) * (2 * math.pi) - math.pi
    circle = env.component(Circle)
    (x, z), radius = circle.hinge, circle.radius
    rows["site_pos"][: len(q), 0] = x + radius * angle.sin()
    rows["site_pos"][: len(q), 2] = z + radius * angle.cos()


def observation(env: Env, turn: bool = False) -> torch.Tensor:
    """The finger's joints, tip, velocities and touch, and in the turn tasks (`turn`) the target and its distance."""
    sim = env.sim
    hinge = sim.get_sensor("spinner")[:, ::2]  # x and z
    tip = sim.get_sensor("tip")[:, ::2] - hinge
    velocity = tuple(sim.get_sensor(name) for name in ("proximal_velocity", "distal_velocity", "hinge_velocity"))
    obs = (
        sim.get_sensor("proximal"),
        sim.get_sensor("distal"),
        tip,
        *velocity,
        sim.get_sensor("touchtop").log1p(),
        sim.get_sensor("touchbottom").log1p(),
    )
    if turn:
        target = sim.get_sensor("target")[:, ::2] - hinge
        distance = (target - tip).norm(dim=-1) - sim.mjm.site("target").size[0]
        obs = (*obs, target, distance)
    return mdp.pack_observation(sim.nworld, *obs)


def reward(env: Env, turn: bool = False) -> torch.Tensor:
    """1 while the hinge spins fast, or in the turn tasks (`turn`) with the tip on the target."""
    sim = env.sim
    if not turn:
        return (sim.get_sensor("hinge_velocity")[:, 0] <= -15).float()
    hinge = sim.get_sensor("spinner")[:, ::2]
    tip = sim.get_sensor("tip")[:, ::2] - hinge
    target = sim.get_sensor("target")[:, ::2] - hinge
    return ((target - tip).norm(dim=-1) - sim.mjm.site("target").size[0] <= 0).float()


SPIN = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, reject_contacts=True)},
    rewards={"task": Reward(reward, weight=1 / 0.02)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
TURN_EASY = replace(
    SPIN,
    scene=Build(build_scene, target_size=0.07),
    observations={
        "policy": [Observation(observation, pure=True, turn=True)],
        "critic": [Observation(observation, pure=True, turn=True)],
    },
    components={
        "circle": Circle,
        "joints": Use(
            mdp.SampleJointState, randomize=place_target, targets=(("site_pos", "target"),), reject_contacts=True
        ),
    },
    rewards={"task": Reward(reward, weight=1 / 0.02, turn=True)},
)
TURN_HARD = replace(TURN_EASY, scene=Build(build_scene, target_size=0.03))
