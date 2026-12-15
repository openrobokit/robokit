"""SPIDER's xhand hand (`SPIDER_MJCF_RIGHT`): presets, the wrist and tips on its sites."""

from pathlib import Path

from robokit.helpers.hand_retargeting.presets import xhand
from robokit.helpers.hand_retargeting.presets._common import site_presets


spec, offline_kinematics, offline_object_collision, physics = site_presets(xhand)
COLLISION_SPHERES = Path(__file__).parent / "spider" / "xhand_collision_spheres.yaml"
"""`xhand`'s URDF spheres on its MJCF's bodies."""
SELF_COLLISION_IGNORE = Path(__file__).parent / "spider" / "xhand_ignore.sphere.yml"
"""`xhand`'s URDF's ignored link pairs on its MJCF's bodies."""


__all__ = [
    "COLLISION_SPHERES",
    "SELF_COLLISION_IGNORE",
    "offline_kinematics",
    "offline_object_collision",
    "physics",
    "spec",
]
