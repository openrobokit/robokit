import warp as wp

from robokit.geom.sample_farthest_points import sample_farthest_points
from robokit.geom.scene import KINDS, MAX_DIST, REFINE_BAND_VOXELS, WarpScene
from robokit.geom.sdf_kernels import (
    SceneData,
    SdfHit,
    SegmentClosest,
    aabb_distance_func,
    capsule_bounding_sphere_func,
    capsule_distance_func,
    closest_point_normal_func,
    closest_point_on_segment_func,
    closest_segment_to_segment_func,
    sphere_distance_func,
)
from robokit.geom.sdf_volume import SdfVolume


wp.config.quiet = True
# wp.init()  # disabled due to conflict with ZED camera SDK

__all__ = [
    "KINDS",
    "MAX_DIST",
    "REFINE_BAND_VOXELS",
    "SceneData",
    "SdfHit",
    "SdfVolume",
    "SegmentClosest",
    "WarpScene",
    "aabb_distance_func",
    "capsule_bounding_sphere_func",
    "capsule_distance_func",
    "closest_point_normal_func",
    "closest_point_on_segment_func",
    "closest_segment_to_segment_func",
    "sample_farthest_points",
    "sphere_distance_func",
]
