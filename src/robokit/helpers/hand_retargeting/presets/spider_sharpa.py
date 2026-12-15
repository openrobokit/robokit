"""SPIDER's sharpa hand (`SPIDER_MJCF_RIGHT`): presets, the wrist and tips on its sites."""

from pathlib import Path

from robokit.helpers.hand_retargeting.presets import sharpa
from robokit.helpers.hand_retargeting.presets._common import site_presets


spec, offline_kinematics, offline_object_collision, physics = site_presets(sharpa)
COLLISION_SPHERES = Path(__file__).parent / "spider" / "sharpa_collision_spheres.yaml"
"""`sharpa`'s URDF spheres on its MJCF's bodies."""
SELF_COLLISION_IGNORE = Path(__file__).parent / "spider" / "sharpa_ignore.sphere.yml"
"""`sharpa`'s URDF's ignored link pairs on its MJCF's bodies."""


__all__ = [
    "COLLISION_SPHERES",
    "SELF_COLLISION_IGNORE",
    "offline_kinematics",
    "offline_object_collision",
    "physics",
    "spec",
]
