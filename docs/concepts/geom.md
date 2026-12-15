# Geometry

`robokit.geom` runs batched SDF queries against scenes of mixed geometry types. Each query
point gets its signed distance (negative inside), the surface normal and the closest surface
point. Collision terms, motion planning and grasp optimization build on it.

## Overview

```
scene.add("box" | "sphere" | "plane" | "capsule" | ... | "mesh" | "volume", data, scene_offsets)
    |  one flat geom table, a group per add
    v
WarpScene.query_sdf(points, scene_offsets)
    1. route each point to its scene
    2. launch one Warp kernel over every group, aggregated through the min
    3. return signed distances (+ normals, closest points)
```

Example usage:

```python
# docs: hide
import numpy as np
import warp as wp
from robokit.geom import WarpScene

device = "cpu"
half_extents = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
scene_offsets = np.array([0, 1], dtype=np.int32)
poses = wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
new_poses = wp.clone(poses)
# docs: endhide
scene = WarpScene(num_scenes=1, device=device).add("box", half_extents, scene_offsets, poses=poses)  # group 0
scene.update(0, poses=new_poses)  # in-place copy of group 0
# docs: hide
assert scene.num_scenes == 1
# docs: endhide
```

`update` copies in place and never reallocates. A query captured in a CUDA graph keeps working
after the scene moves.

## Geom Types

| Kind          | `data` (MuJoCo's sizes)               | SDF                    |
| ------------- | ------------------------------------- | ---------------------- |
| `"box"`       | half extents                          | analytical             |
| `"sphere"`    | radii                                 | analytical             |
| `"plane"`     | `None`: local `z=0` halfspaces, posed | analytical             |
| `"capsule"`   | radius, half length on z              | analytical             |
| `"ellipsoid"` | radii                                 | analytical             |
| `"cylinder"`  | radius, half length on z              | analytical             |
| `"mesh"`      | triangle meshes                       | mesh BVH or baked grid |
| `"volume"`    | pre-baked `SdfVolume` grids           | trilinear grid sample  |

Every group takes `scene_offsets`, which assign its elements to scenes (default: all in one
scene). `poses` and `scales` are optional. Set `capacity` to add elements later without
reallocating. `scene.update(i, ...)` changes the `i`-th group, counting `add` calls from 0.

## Query

```python
# docs: hide
import numpy as np
import warp as wp
from robokit.geom import WarpScene

device = "cpu"
half_extents = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
poses = wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
scene = WarpScene(1, device).add("box", half_extents, poses=poses)
points = wp.array([[1, 0, 0]], dtype=wp.vec3, device=device)
scene_offsets = wp.array([0, 1], dtype=wp.int32, device=device)
# docs: endhide
sdf = scene.query_sdf(points, scene_offsets, distance_only=True)  # query the whole scene, but skip normals/closest
sdf, normals, closest = scene.query_sdf(points, scene_offsets)  # min aggregate over all geoms
# docs: hide
np.testing.assert_allclose(sdf.numpy(), [0.5])
# docs: endhide
```

- Batching: one `WarpScene` holds `num_scenes` independent scenes. `scene_offsets` or per-point
  `scene_indices` map each query point to its scene.
- Masking: `query_mask` skips masked points.
- Gradients: `query_sdf_torch(points, offsets, poses={i: T})` is differentiable in the points
  and any pose or scale overrides, keyed by group index `i`.
- Rays: `query_ray(origins, directions)` returns each ray's first surface (distance, world
  normal, row) on every kind, as MuJoCo's `mj_ray`. With `T_world_frame` it also meets geoms on
  frames, and `groups` keeps only some MuJoCo geom groups. `render_depth(K, T_world_camera, H, W)`
  casts a pinhole camera's rays into a depth image. `Sim.cast_rays` casts each world's rays with
  it (lidars, height scans); `from_mujoco` turns height fields into meshes.

### Mesh Level-of-Detail

A baked SDF grid speeds up mesh queries. `scene.add("mesh", meshes, enable_sdf=True,
sdf_voxel_size=0.01)` bakes one per mesh and caches it under `~/.robokit/sdf_cache`. Queries
then cascade:

```
outside the padded AABB -> AABB distance + padding
inside the grid         -> O(1) grid sample
near the surface        -> exact mesh BVH
```
