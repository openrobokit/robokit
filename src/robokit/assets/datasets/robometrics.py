"""robometrics' Panda problems (MotionBenchMaker, MPiNets) and their obstacles as robokit collision scenes."""

from typing import Dict, List, Tuple

import numpy as np
import trimesh
import warp as wp

from robokit.geom import WarpScene
from robokit.utils.warp_utils import wp_device_type


def load_problems(dataset: str) -> Dict[str, List[dict]]:
    """A set's problems by scene ("demo", "motion_benchmaker" or "mpinets"), as the `robometrics` package gives them.

    Returns:
        Each problem's `start`, `goal_pose`, `goal_ik` and `obstacles`: `{"cuboid" | "cylinder" | "mesh": {name: ...}}`.

    >>> sorted(load_problems("motion_benchmaker"))[0]  # doctest: +SKIP
    'bookshelf_small_panda'
    """
    import robometrics.datasets  # pyright: ignore[reportMissingImports]

    return getattr(robometrics.datasets, f"{dataset}_raw")()


def obstacle_trimeshes(obstacles: dict, obb: bool = False) -> Dict[str, trimesh.Trimesh]:
    """Each obstacle's mesh in the world frame as `{"kind/name": mesh}`; `obb` takes oriented bounding boxes.

    Example:
        >>> box = {"dims": [0.2, 0.2, 0.2], "pose": [0.5, 0, 0.3, 1, 0, 0, 0]}
        >>> meshes = obstacle_trimeshes({"cuboid": {"box": box}})
        >>> list(meshes), meshes["cuboid/box"].bounds[1].round(2).tolist()
        (['cuboid/box'], [0.6, 0.1, 0.4])
    """
    meshes = {}
    for kind in ("cuboid", "cylinder", "mesh"):
        for name, obstacle in obstacles.get(kind, {}).items():
            if kind == "cuboid":
                mesh = trimesh.creation.box(extents=obstacle["dims"])
            elif kind == "cylinder":
                mesh = trimesh.creation.cylinder(radius=obstacle["radius"], height=obstacle["height"], sections=16)
            else:
                mesh = trimesh.Trimesh(
                    vertices=np.array(obstacle["vertices"], dtype=np.float64),
                    faces=np.array(obstacle["faces"], dtype=np.int32),
                )
            if kind != "mesh" or "pose" in obstacle:
                matrix = trimesh.transformations.quaternion_matrix(obstacle["pose"][3:7])
                matrix[:3, 3] = obstacle["pose"][:3]
                mesh.apply_transform(matrix)
            meshes[f"{kind}/{name}"] = mesh.bounding_box_oriented.to_mesh() if obb else mesh
    return meshes


def obstacles_to_warp_meshes(obstacles: dict, device: wp_device_type, obb: bool = False) -> List[wp.Mesh]:
    """Each obstacle's `obstacle_trimeshes` mesh as a `wp.Mesh`, cuboids, cylinders, then meshes."""
    return [
        wp.Mesh(
            points=wp.array(np.array(m.vertices, dtype=np.float32), dtype=wp.vec3, device=device),
            indices=wp.array(np.ravel(np.array(m.faces, dtype=np.int32)), dtype=int, device=device),
        )
        for m in obstacle_trimeshes(obstacles, obb).values()
    ]


def obstacles_to_box_data(obstacles: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box data `(half_extents, T_world_box, offsets)` of cuboids and cylinders; meshes raise.

    Example:
        >>> box = {"dims": [0.2, 0.4, 0.6], "pose": [0.5, 0, 0.3, 1, 0, 0, 0]}
        >>> half, T_world_box, offsets = obstacles_to_box_data({"cuboid": {"box": box}})
        >>> half.astype(float).round(2).tolist(), T_world_box[0, :3, 3].astype(float).round(2).tolist()
        ([[0.1, 0.2, 0.3]], [0.5, 0.0, 0.3])
    """
    if obstacles.get("mesh"):
        raise ValueError("Primitive collision does not support mesh obstacles.")
    half_extents, T_world_box = [], []
    for kind in ("cuboid", "cylinder"):
        for obstacle in obstacles.get(kind, {}).values():
            T_obstacle_box = np.eye(4)
            if kind == "cuboid":
                half_extents.append(np.array(obstacle["dims"], dtype=np.float32) / 2.0)
            else:  # a cylinder's box: its trimesh cylinder's oriented bounding box
                box = trimesh.creation.cylinder(
                    radius=obstacle["radius"], height=obstacle["height"]
                ).bounding_box_oriented
                half_extents.append(np.array(box.primitive.extents, dtype=np.float32) / 2.0)
                T_obstacle_box = box.primitive.transform
            T_world_obstacle = trimesh.transformations.quaternion_matrix(obstacle["pose"][3:7])
            T_world_obstacle[:3, 3] = obstacle["pose"][:3]
            T_world_box.append((T_world_obstacle @ T_obstacle_box).astype(np.float32))
    n = len(half_extents)
    half = np.stack(half_extents).astype(np.float32) if n else np.zeros((0, 3), dtype=np.float32)
    poses = np.stack(T_world_box).astype(np.float32) if n else np.zeros((0, 4, 4), dtype=np.float32)
    return half, poses, np.array([0, n], dtype=np.int32)


def _merge_warp_meshes(meshes: List[wp.Mesh], device: wp_device_type) -> wp.Mesh:
    """Concatenate meshes into one, each one's faces offset by the vertices before it."""
    vertices, faces, offset = [], [], 0
    for mesh in meshes:
        points = np.asarray(mesh.points.numpy(), dtype=np.float32)
        vertices.append(points)
        faces.append(np.asarray(mesh.indices.numpy(), dtype=np.int32).reshape(-1, 3) + offset)
        offset += len(points)
    return wp.Mesh(
        points=wp.array(np.concatenate(vertices, axis=0).astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(np.concatenate(faces, axis=0).astype(np.int32).reshape(-1), dtype=int, device=device),
    )


def build_obstacle_scene(
    obstacles: dict, device: wp_device_type, use_box_collision: bool
) -> Tuple[WarpScene, List[wp.Mesh]]:
    """A one-group scene to plan in (boxes, else one merged SDF mesh) and the exact meshes to score plans against.

    Example:
        >>> box = {"dims": [0.2, 0.2, 0.2], "pose": [0.5, 0, 0.3, 1, 0, 0, 0]}
        >>> scene, meshes = build_obstacle_scene({"cuboid": {"box": box}}, "cpu", use_box_collision=True)
        >>> scene.kinds(), len(meshes)
        (['box'], 1)
    """
    meshes = obstacles_to_warp_meshes(obstacles, device)
    scene = WarpScene(1, device)
    if use_box_collision:
        half, poses, offsets = obstacles_to_box_data(obstacles)
        empty = len(half) == 0  # an empty box group starts from one box, then drops it
        scene.add(
            "box",
            np.zeros((1, 3), dtype=np.float32) if empty else half,
            poses=np.eye(4, dtype=np.float32)[None] if empty else poses,
            capacity=512,  # room for any later problem's boxes, for `update_obstacle_scene`
        )
        if empty:
            scene.update(0, half, offsets, poses=poses)
    elif meshes:
        scene.add("mesh", [_merge_warp_meshes(meshes, device)], enable_sdf=True, capacity=1)
    return scene, meshes


def update_obstacle_scene(scene: WarpScene, obstacles: dict, device: wp_device_type) -> List[wp.Mesh]:
    """Swap `build_obstacle_scene`'s group to `obstacles` in place and return their exact meshes."""
    meshes = obstacles_to_warp_meshes(obstacles, device)
    if not scene.num_groups:
        if meshes:
            raise ValueError("Cannot add obstacles to a scene built empty.")
        return meshes
    if scene.kinds()[0] == "box":
        half, poses, offsets = obstacles_to_box_data(obstacles)
        scene.update(0, half, offsets, poses=poses)
    else:
        merged = [_merge_warp_meshes(meshes, device)] if meshes else []
        scene.update(0, merged, np.array([0, len(merged)], dtype=np.int32))
    return meshes


__all__ = [
    "build_obstacle_scene",
    "load_problems",
    "obstacle_trimeshes",
    "obstacles_to_box_data",
    "obstacles_to_warp_meshes",
    "update_obstacle_scene",
]
