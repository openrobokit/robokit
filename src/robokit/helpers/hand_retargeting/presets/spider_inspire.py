"""SPIDER's inspire hand (`SPIDER_MJCF_RIGHT`): presets, the wrist and tips on its sites, joints linked."""

from dataclasses import replace
from pathlib import Path

from robokit.helpers.hand_retargeting.presets import inspire
from robokit.helpers.hand_retargeting.presets._common import site_presets


spec, offline_kinematics, offline_object_collision, physics = site_presets(inspire)
spec = replace(spec, mimic_by_name={  # the hand's linkage, our URDF's mimics: its MJCF frees these joints
    "right_thumb_intermediate_joint": ("right_thumb_proximal_pitch_joint", 1.334, 0.0),
    "right_thumb_distal_joint": ("right_thumb_proximal_pitch_joint", 0.667, 0.0),
    **{f"right_{f}_intermediate_joint": (f"right_{f}_proximal_joint", 1.06399, -0.04545)
       for f in ("index", "middle", "ring", "pinky")},
})  # fmt: skip
COLLISION_SPHERES = Path(__file__).parent / "spider" / "inspire_collision_spheres.yaml"
"""`inspire`'s URDF spheres on its MJCF's bodies."""
SELF_COLLISION_IGNORE = Path(__file__).parent / "spider" / "inspire_ignore.sphere.yml"
"""`inspire`'s URDF's ignored link pairs on its MJCF's bodies."""


__all__ = [
    "COLLISION_SPHERES",
    "SELF_COLLISION_IGNORE",
    "offline_kinematics",
    "offline_object_collision",
    "physics",
    "spec",
]
