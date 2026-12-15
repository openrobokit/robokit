"""Swim to a target with six or fifteen links."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch
from mujoco import MjSpec, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


if TYPE_CHECKING:
    from robokit.sim import Sim


def build_spec(links: int) -> MjSpec:
    """Construct the swimmer scene with the given number of links."""
    spec = mjcf_scene.procedural_spec("swimmer", 0.002, disabled=("contact",), density=3000)
    defaults = mjcf_scene.main_defaults(spec)
    swimmer_defaults = spec.add_default("swimmer", defaults)
    swimmer_defaults.joint.type = mjtJoint.mjJNT_HINGE
    swimmer_defaults.joint.pos[:3] = (0, -0.05, 0)
    swimmer_defaults.joint.axis[:3] = (0, 0, 1)
    swimmer_defaults.joint.limited = mjtLimited.mjLIMITED_TRUE
    swimmer_defaults.joint.solref_limit[:2] = (0.05, 1)
    swimmer_defaults.joint.solimp_limit[:3] = (0, 0.8, 0.1)
    swimmer_defaults.joint.armature = 1e-06
    inertial_defaults = spec.add_default("inertial", swimmer_defaults)
    inertial_defaults.geom.type = mjtGeom.mjGEOM_BOX
    inertial_defaults.geom.size[:3] = (0.001, 0.05, 0.01)
    inertial_defaults.geom.rgba[:4] = (0, 0, 0, 0)
    inertial_defaults.geom.mass = 0.01
    visual_defaults = spec.add_default("visual", swimmer_defaults)
    visual_defaults.geom.type = mjtGeom.mjGEOM_CAPSULE
    visual_defaults.geom.size[:1] = 0.01
    visual_defaults.geom.fromto[:6] = (0, -0.05, 0, 0, 0.05, 0)
    visual_defaults.geom.material = "self"
    visual_defaults.geom.mass = 0
    swimmer_defaults.site.size[:1] = 0.01
    swimmer_defaults.site.rgba[:4] = (0, 0, 0, 0)
    free_defaults = spec.add_default("free", defaults)
    free_defaults.joint.limited = mjtLimited.mjLIMITED_FALSE
    mjcf_scene.joint_dynamics(free_defaults, stiffness=0)
    free_defaults.joint.armature = 0
    defaults.actuator.gear[:1] = 0.0005
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    defaults.actuator.ctrlrange[:2] = (-1, 1)
    world = spec.worldbody
    world.add_geom(name="ground", type=mjtGeom.mjGEOM_PLANE, size=(2, 2, 0.1), material="grid")
    head = world.add_body(name="head", pos=(0, 0, 0.05), childclass="swimmer")
    head.add_light(default=swimmer_defaults, name="light_1", diffuse=(0.8, 0.8, 0.8), pos=(0, 0, 1.5))
    head.add_geom(
        default=swimmer_defaults,
        name="head",
        type=mjtGeom.mjGEOM_ELLIPSOID,
        size=(0.02, 0.04, 0.017),
        pos=(0, -0.022, 0),
        material="self",
        mass=0,
    )
    head.add_geom(
        default=swimmer_defaults,
        name="nose",
        type=mjtGeom.mjGEOM_SPHERE,
        pos=(0, -0.06, 0),
        size=(0.004, 0, 0),
        material="effector",
        mass=0,
    )
    head.add_geom(
        default=swimmer_defaults,
        name="eyes",
        type=mjtGeom.mjGEOM_CAPSULE,
        fromto=(-0.006, -0.054, 0.005, 0.006, -0.054, 0.005),
        size=(0.004, 0, 0),
        material="eye",
        mass=0,
    )
    scale = links / 6
    head.add_camera(
        default=swimmer_defaults,
        name="tracking1",
        pos=(0, -0.2 * scale, 0.5 * scale),
        xyaxes=(1, 0, 0, 0, 1, 1),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
        fovy=60,
    )
    head.add_camera(
        default=swimmer_defaults,
        name="tracking2",
        pos=(-0.9 * scale, 0.5 * scale, 0.15 * scale),
        xyaxes=(0, -1, 0, 0.3, 0, 1),
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
        fovy=60,
    )
    head.add_camera(default=swimmer_defaults, name="eyes", pos=(0, -0.058, 0.005), xyaxes=(-1, 0, 0, 0, 0, 1))
    head.add_joint(default=free_defaults, name="rootx", type=mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0), pos=(0, -0.05, 0))
    head.add_joint(default=free_defaults, name="rooty", type=mjtJoint.mjJNT_SLIDE, axis=(0, 1, 0), pos=(0, -0.05, 0))
    head.add_joint(default=free_defaults, name="rootz", type=mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), pos=(0, -0.05, 0))
    head.add_geom(default=inertial_defaults, name="inertial")
    head.add_geom(default=visual_defaults, name="visual")
    head.add_site(default=swimmer_defaults, name="head")
    segment = head
    for i in range(links - 1):
        segment = segment.add_body(name=f"segment_{i}", pos=(0, 0.1, 0))
        segment.add_geom(default=visual_defaults, name=f"visual_{i}")
        segment.add_geom(default=inertial_defaults, name=f"inertial_{i}")
        segment.add_site(default=swimmer_defaults, name=f"site_{i}")
        segment.add_joint(default=swimmer_defaults, name=f"joint_{i}", range=(-60 / scale, 60 / scale))
    world.add_geom(name="target", type=mjtGeom.mjGEOM_SPHERE, pos=(1, 1, 0.05), size=(0.1, 0, 0), material="target")
    world.add_light(name="target_light", diffuse=(1, 1, 1), pos=(1, 1, 1.5))
    for i in range(links - 1):
        mjcf_scene.motor(spec, f"motor_{i}", f"joint_{i}")
    spec.add_sensor(name="nose_pos", objtype=mjtObj.mjOBJ_GEOM, objname="nose", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(name="target_pos", objtype=mjtObj.mjOBJ_GEOM, objname="target", type=mjtSensor.mjSENS_FRAMEPOS)
    spec.add_sensor(name="head_xaxis", objtype=mjtObj.mjOBJ_XBODY, objname="head", type=mjtSensor.mjSENS_FRAMEXAXIS)
    spec.add_sensor(name="head_yaxis", objtype=mjtObj.mjOBJ_XBODY, objname="head", type=mjtSensor.mjSENS_FRAMEYAXIS)
    spec.add_sensor(name="head_vel", type=mjtSensor.mjSENS_VELOCIMETER, objtype=mjtObj.mjOBJ_SITE, objname="head")
    spec.add_sensor(name="head_gyro", type=mjtSensor.mjSENS_GYRO, objtype=mjtObj.mjOBJ_SITE, objname="head")
    for i in range(links - 1):
        spec.add_sensor(
            name=f"velocimeter_{i}", type=mjtSensor.mjSENS_VELOCIMETER, objtype=mjtObj.mjOBJ_SITE, objname=f"site_{i}"
        )
        spec.add_sensor(name=f"gyro_{i}", type=mjtSensor.mjSENS_GYRO, objtype=mjtObj.mjOBJ_SITE, objname=f"site_{i}")
    return spec


def build_scene(*, device: Optional[str] = None, links: int) -> Scene:
    """Build the swimmer simulation for the selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec(links))
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh=True)


def _target_xy(env: Env) -> torch.Tensor:
    """The target's position in the head's frame."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    offset = data.geom_xpos[:, mjm.geom("target").id] - data.geom_xpos[:, mjm.geom("nose").id]
    return (offset[:, None, :] @ quaternion_to_matrix(data.xquat)[:, mjm.body("head").id]).squeeze(1)[:, :2]


def observation(env: Env) -> torch.Tensor:
    """The joint angles, the target in the head's frame and the bodies' velocities."""
    sim = env.sim
    data = sim.data.torch
    body_vel = data.sensordata[:, 12:].reshape(sim.nworld, -1, 6)
    body_vel = torch.cat((body_vel[:, :, :2], body_vel[:, :, 5:]), dim=2)  # the velocities' x and y, the gyros' z
    return mdp.pack_observation(sim.nworld, data.qpos[:, 3:], _target_xy(env), body_vel)


def reward(env: Env) -> torch.Tensor:
    """1 with the nose in the target, falling with the distance outside it."""
    radius = env.sim.mjm.geom("target").size[0]
    dist = (_target_xy(env).norm(dim=-1) - radius).clamp_min(0) / (5 * radius)
    return (1 / (1 + 9 * dist.square())).float()


def _target(
    _env: Any,
    _sim: "Sim",
    _ids: torch.Tensor,
    q: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    rng: Optional[torch.Generator],
):
    kw = {"device": q.device, "dtype": q.dtype, "generator": rng}
    n = len(q)
    box = torch.where(torch.rand((n, 1), **kw) < 0.2, 0.3, 2.0)
    xy = box * (2 * torch.rand((n, 2), **kw) - 1)
    targets["geom_pos"][:n, :2] = xy
    targets["light_pos"][:n, :2] = xy


SWIMMER6 = EnvConfig(
    num_envs=4096,
    dt=0.03,
    scene=Build(build_scene, links=6),
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={
        "joints": Use(
            mdp.SampleJointState, randomize=_target, targets=(("geom_pos", "target"), ("light_pos", "target_light"))
        )
    },
    rewards={"task": Reward(reward, weight=1 / 0.03)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
SWIMMER15 = replace(SWIMMER6, scene=Build(build_scene, links=15))
