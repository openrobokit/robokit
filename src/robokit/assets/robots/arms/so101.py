"""Procedural SO-101 arm geometry with measured joint axes and position drives."""

from dataclasses import dataclass
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]


@dataclass(frozen=True)
class Arm:
    """The arm joint order, reference angles and limits in radians."""

    joints: Tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    home: Tuple[float, ...] = (0.0, -0.6, 0.8, 0.6, 0.0, 0.0)
    limits: Tuple[Tuple[float, float], ...] = (
        (-1.920, 1.920),
        (-1.745, 1.745),
        (-1.690, 1.690),
        (-1.658, 1.658),
        (-2.744, 2.841),
        (-0.175, 1.7453),
    )


ARM = Arm()


def add_arm(spec: mujoco.MjSpec, mount_height: float, *, ik: bool = False):
    """Add the SO-101 and its drives to a radian-valued scene specification."""
    arm = spec.worldbody.add_body(name="arm/base", pos=(0, 0, mount_height))
    arm.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(0, 0, 0.045), size=(0.043, 0.015), rgba=(0.15, 0.18, 0.2, 1))
    offsets = (
        (0.02307, 0.02079, 0.09488),
        (0.03040, -0.01828, 0.05420),
        (-0.04045, 0, 0.10872),
        (0.13324, 0, -0.02170),
        (0.04257, 0.01810, -0.04383),
    )
    axes = ((0, 0, -1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (-0.69671, 0, 0.71735))
    gains = ((48.42, 3.33), (47.78, 2.56), (14.72, 0.34), (43.61, 4.14), (54.87, 2.97))
    inertias = (0.06762, 0.02765, 0.03772, 0.05071, 0.05490)
    segments = (*offsets[1:], (0.025, 0, -0.010))
    for i, (offset, segment, axis, (kp, kv), inertia) in enumerate(zip(offsets, segments, axes, gains, inertias)):
        name = ARM.joints[i]
        arm = arm.add_body(name=f"arm/{name}_link", pos=offset, gravcomp=1.0 if ik else 0.0)
        joint = arm.add_joint(
            name=f"arm/{name}", axis=axis, ref=ARM.home[i], range=ARM.limits[i], armature=inertia, damping=0.06
        )
        arm.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, *segment),
            size=(0.015, 0, 0),
            mass=0.16,
            contype=0,
            conaffinity=0,
            rgba=(0.22, 0.28, 0.34, 1),
        )
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=ARM.limits[i],
            forcerange=(-10, 10) if ik else (-3.35, 3.35),
        )
        actuator.set_to_position(kp=400 if ik else kp, kv=20 if ik else kv)
    palm = arm.add_body(name="arm/palm", quat=(0.92665, 0, -0.37593, 0), gravcomp=1.0 if ik else 0.0)
    palm.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.018, 0.016, 0.008),
        mass=0.05,
        contype=0,
        conaffinity=0,
    )
    palm.add_site(name="arm/eef", size=(0.004, 0, 0), group=3)
    jaw = palm.add_body(name="arm/jaw", pos=(0.0202, 0.0188, -0.0234), gravcomp=1.0 if ik else 0.0)
    jaw.add_joint(name="arm/gripper", axis=(0, -1, 0), range=ARM.limits[-1], armature=0.07762, damping=0.05)
    for hand, pos in ((jaw, (0, 0, -0.036)), (palm, (-0.033, 0.0188, -0.059))):
        hand.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.005, 0.016, 0.027),
            pos=pos,
            mass=0.024,
            friction=(1.35, 0.015, 0.001),
            condim=4,
            rgba=(0.13, 0.15, 0.17, 1),
        )
    actuator = spec.add_actuator(
        name="arm/gripper",
        target="arm/gripper",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrlrange=ARM.limits[-1],
        forcerange=(-1.0, 1.0) if ik else (-3.35, 3.35),
    )
    actuator.set_to_position(kp=17.8 if ik else 68.25, kv=0.6 if ik else 2.82)
