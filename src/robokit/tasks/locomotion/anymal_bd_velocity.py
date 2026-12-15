"""Follow planar velocity commands with independent ANYmal B and D chassis profiles."""

from dataclasses import replace
from math import degrees
from typing import Literal

from robokit.env import Build, Scene
from robokit.tasks.locomotion.anymal_velocity import ANYMAL_C_ROUGH_VELOCITY, ANYMAL_C_VELOCITY
from robokit.tasks.locomotion.anymal_velocity import build_scene as build_anymal_velocity
from robokit.tasks.locomotion.quadruped import AnymalProfile


def build_scene(model: Literal["B", "D"], rough: bool = False) -> Scene:
    """Build each chassis from its own hinge spacing, limb masses and contact primitives."""
    if model == "B":
        wide_range = (-degrees(9.42), degrees(9.42))
        profile = AnymalProfile(
            hip=(0.277, 0.116, 0.0),
            thigh=(0.0635, 0.041, 0.0),
            shank=(0.0, 0.109, -0.250),
            foot=(0.100, -0.020, -0.298),
            calf=(0.100, -0.020, -0.298),
            trunk_halfsize=(0.2655, 0.135, 0.120),
            mass=(16.5, 1.425, 1.635, 0.347, 0.050),
            abduction=wide_range,
            hip_flexion=wide_range,
            knee_flexion=wide_range,
            foot_radius=0.031,
            trunk_z=0.08,
            leg_shells=False,
            knee_collider=(0.0, 0.069, -0.250, 0.060, 0.060),
            shin_collider=(0.100, -0.020, -0.1606, 0.015, 0.125),
        )
    else:
        profile = AnymalProfile(
            hip=(0.304, 0.109, 0.0),
            thigh=(0.069, 0.006, 0.0),
            shank=(0.0, 0.1805, -0.285),
            foot=(0.100, 0.0141, -0.3621),
            calf=(0.100, 0.0141, -0.3621),
            trunk_halfsize=(0.47, 0.12, 0.12),
            mass=(24.0, 0.366, 5.132, 0.500, 0.296),
            abduction=(-45.0, 35.0),
            hip_flexion=(-540.0, 540.0),
            knee_flexion=(-540.0, 540.0),
            foot_radius=0.03145,
            rounded_trunk=True,
            leg_shells=False,
        )
    return build_anymal_velocity(rough=rough, height=0.6 if model == "B" else 0.65, profile=profile)


ANYMAL_B_VELOCITY = replace(ANYMAL_C_VELOCITY, scene=Build(build_scene, model="B"))
ANYMAL_B_ROUGH_VELOCITY = replace(ANYMAL_C_ROUGH_VELOCITY, scene=Build(build_scene, model="B", rough=True))
ANYMAL_D_VELOCITY = replace(ANYMAL_C_VELOCITY, scene=Build(build_scene, model="D"))
ANYMAL_D_ROUGH_VELOCITY = replace(ANYMAL_C_ROUGH_VELOCITY, scene=Build(build_scene, model="D", rough=True))
