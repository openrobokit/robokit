"""Torque-controlled Humanoid walking toward a distant target on flat ground."""

import math
from dataclasses import replace
from typing import Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
from mujoco import mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor  # pyright: ignore[reportMissingImports]

from robokit.env import Observation, Reward, Scene, Termination, Use
from robokit.sim import mjcf_scene
from robokit.tasks.locomotion.ant import ANT, Walk, build_walk_scene, failure_cost, fallen


FEET = ("left_foot", "right_foot")
_LIMIT_RESPONSE = {
    "upper_arm:0": (0.69730, 0.59877),
    "upper_arm:1": (0.55594, 0.67059),
    "lower_arm": (0.20083, 0.04990),
    "lower_waist:0": (0.63384, 0.44408),
    "lower_waist:1": (0.69465, 0.42420),
    "pelvis": (0.70353, 0.02666),
    "thigh:0": (1.71444, 0.38186),
    "thigh:1": (0.80760, 0.39342),
    "thigh:2": (0.20174, 1.11321),
    "shin": (0.22742, 0.04689),
    "foot:0": (0.71565, 0.59104),
    "foot:1": (0.65117, 0.61962),
}


def _link(
    spec: mujoco.MjSpec,
    parent: mujoco.MjsBody,
    name: str,
    pos: Tuple[float, float, float],
    quat: Tuple[float, float, float, float] = (1, 0, 0, 0),
) -> mujoco.MjsBody:
    """Add a child body that does not collide with its parent."""
    body = parent.add_body(name=name, pos=pos, quat=quat)
    spec.add_exclude(bodyname1=parent.name, bodyname2=name)
    return body


def _capsule(body: mujoco.MjsBody, radius: float, ends: Tuple[float, ...]):
    body.add_geom(
        type=mjtGeom.mjGEOM_CAPSULE,
        size=(radius, 0, 0),
        fromto=ends,
        rgba=(0.31, 0.52, 0.61, 1),
        friction=(1, 0.005, 0.0001),
    )


def _hinge(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    name: str,
    axis: Tuple[float, float, float],
    limits: Tuple[float, float],
    gear: float,
    stiffness: float,
    damping: float,
    anchor: Tuple[float, float, float] = (0, 0, 0),
):
    joint = body.add_joint(
        name=name,
        type=mjtJoint.mjJNT_HINGE,
        pos=anchor,
        axis=axis,
        range=limits,
        limited=mjtLimited.mjLIMITED_TRUE,
        armature=0.01,
        solref_limit=_LIMIT_RESPONSE[name.replace("left_", "").replace("right_", "")],
    )
    for param, value in (("damping", damping), ("stiffness", stiffness)):
        array = getattr(joint, param)
        if isinstance(array, float):
            setattr(joint, param, value)
        else:
            array[0] = value
    mjcf_scene.motor(spec, name, name, gear=gear, limits=(-1, 1))


def _add_arm(spec: mujoco.MjSpec, torso: mujoco.MjsBody, side: str, sy: int):
    arm = _link(spec, torso, f"{side}_upper_arm", (0, sy * 0.17, 0.06))
    _capsule(arm, 0.04, (0, 0, 0, 0.16, sy * 0.16, -0.16))
    forearm = _link(spec, arm, f"{side}_lower_arm", (0.18, sy * 0.18, -0.18))
    _capsule(forearm, 0.031, (0.01, -sy * 0.01, 0.01, 0.17, -sy * 0.17, 0.17))
    hand = _link(spec, forearm, f"{side}_hand", (0.18, -sy * 0.18, 0.18))
    hand.add_geom(type=mjtGeom.mjGEOM_SPHERE, size=(0.04, 0, 0), rgba=(0.29, 0.68, 0.61, 1))
    across = (-2 * sy / math.sqrt(6), 1 / math.sqrt(6), -sy / math.sqrt(6))
    elbow = (0, -1 / math.sqrt(2), -sy / math.sqrt(2))
    _hinge(spec, arm, f"{arm.name}:0", across, (-90, 70), 67.5, 10, 5)
    _hinge(spec, arm, f"{arm.name}:1", elbow, (-90, 70), 67.5, 10, 5)
    _hinge(spec, forearm, forearm.name, elbow, (-90, 50), 45, 2, 1)


def build_spec() -> mujoco.MjSpec:
    """Build a capsule-and-sphere body with 21 articulated joints and instrumented ankles."""
    spec = mjcf_scene.procedural_spec("humanoid", 1 / 240, disabled=("filterparent",))
    world = spec.worldbody
    world.add_light(pos=(0, -2, 4), dir=(0, 1, -2))
    world.add_geom(name="floor", type=mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1), rgba=(0.29, 0.32, 0.33, 1))
    torso = world.add_body(name="torso", pos=(0, 0, 1.34))
    torso.add_freejoint(name="base")
    _capsule(torso, 0.07, (0, -0.07, 0, 0, 0.07, 0))
    _capsule(torso, 0.06, (-0.01, -0.06, -0.12, -0.01, 0.06, -0.12))
    head = _link(spec, torso, "head", (0, 0, 0.19))
    head.add_geom(type=mjtGeom.mjGEOM_SPHERE, size=(0.09, 0, 0), rgba=(0.29, 0.68, 0.61, 1))
    _add_arm(spec, torso, "left", 1)
    bend_quat = (math.cos(0.002), 0, -math.sin(0.002), 0)
    waist = _link(spec, torso, "lower_waist", (-0.01, 0, -0.26), bend_quat)
    _capsule(waist, 0.06, (0, -0.06, 0, 0, 0.06, 0))
    _hinge(spec, waist, "lower_waist:0", (0, 0, 1), (-45, 45), 67.5, 20, 5, (0, 0, 0.065))
    _hinge(spec, waist, "lower_waist:1", (0, 1, 0), (-75, 30), 67.5, 20, 5, (0, 0, 0.065))
    pelvis = _link(spec, waist, "pelvis", (0, 0, -0.165), bend_quat)
    _capsule(pelvis, 0.09, (-0.02, -0.07, 0, -0.02, 0.07, 0))
    _hinge(spec, pelvis, "pelvis", (1, 0, 0), (-35, 35), 67.5, 10, 5, (0, 0, 0.1))
    for side, sy in (("left", 1), ("right", -1)):
        thigh = _link(spec, pelvis, f"{side}_thigh", (0, sy * 0.1, -0.04))
        _capsule(thigh, 0.06, (0, 0, 0, 0, -sy * 0.01, -0.34))
        _hinge(spec, thigh, f"{thigh.name}:0", (-sy, 0, 0), (-45, 15), 45, 10, 5)
        _hinge(spec, thigh, f"{thigh.name}:1", (0, 1, 0), (-120, 45), 135, 20, 5)
        _hinge(spec, thigh, f"{thigh.name}:2", (0, 0, -sy), (-60, 35), 45, 10, 5)
        shin = _link(spec, thigh, f"{side}_shin", (0, -sy * 0.01, -0.403))
        _capsule(shin, 0.049, (0, 0, 0, 0, 0, -0.30))
        _hinge(spec, shin, shin.name, (0, -1, 0), (-160, 2), 90, 5, 0.1, (0, 0, 0.02))
        foot = _link(spec, shin, f"{side}_foot", (0, 0, -0.39))
        _capsule(foot, 0.027, (-0.07, sy * 0.02, 0, 0.14, sy * 0.04, 0))
        _capsule(foot, 0.027, (-0.07, 0, 0, 0.14, -sy * 0.02, 0))
        _hinge(spec, foot, f"{foot.name}:0", (0, 1, 0), (-50, 50), 22.5, 2, 1, (0, 0, 0.08))
        _hinge(
            spec, foot, f"{foot.name}:1", (2 / math.sqrt(5), 0, 1 / math.sqrt(5)), (-50, 50), 22.5, 2, 1, (0, 0, 0.08)
        )
        foot.add_site(
            name=foot.name, pos=(0, 0, 0.08), quat=(0.162460, 0.688191, 0.688191, 0.162460), size=(0.008, 0, 0)
        )
        for measure, kind in (("force", mjtSensor.mjSENS_FORCE), ("torque", mjtSensor.mjSENS_TORQUE)):
            spec.add_sensor(name=f"{foot.name}_{measure}", type=kind, objtype=mjtObj.mjOBJ_SITE, objname=foot.name)
    _add_arm(spec, torso, "right", -1)
    return spec


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Build the Humanoid walking scene on the environment's selected physics backend."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    model.opt.disableflags |= mujoco.mjtDisableBit.__members__.get("mjDSBL_MULTICCD", 0)
    return build_walk_scene(model, device=device)


HUMANOID = replace(
    ANT,
    scene=build_scene,
    observations={
        "policy": [Observation(Walk.observe, pure=True, velocity_scale=0.1, angular_scale=0.25, wrench_scale=0.01)],
        "critic": [Observation(Walk.observe, pure=True, velocity_scale=0.1, angular_scale=0.25, wrench_scale=0.01)],
    },
    components={**ANT.components, "walk": Use(Walk, feet=FEET, home=None)},
    rewards={
        **ANT.rewards,
        "walking": Reward(
            Walk.reward, weight=1.0, alive=2.0, effort=0.01, energy=0.005, limit_cost=0.25, limit_threshold=0.98
        ),
        "fall": Reward(failure_cost, weight=-1.0),
    },
    terminations={**ANT.terminations, "fall": Termination(fallen, height=0.8)},
)
