"""Convex collision example: drag two convex shapes, see their distance and closest (or deepest) points."""

import time

import numpy as np
import trimesh
import viser
import warp as wp

from robokit.geom import WarpScene
from robokit.utils.warp_utils import wp_vec7


# MuJoCo sizes: radius; radius, half length; radii; radius, half length; half extents
SHAPES = {
    "sphere": (0.05, 0.0, 0.0),
    "capsule": (0.03, 0.06, 0.0),
    "ellipsoid": (0.06, 0.04, 0.08),
    "cylinder": (0.04, 0.06, 0.0),
    "box": (0.05, 0.04, 0.07),
    "mesh": (0.0, 0.0, 0.0),
}


def shape_mesh(kind: str, size: tuple, hull: np.ndarray) -> trimesh.Trimesh:
    """The shape's surface for display, in its frame (axis along z)."""
    a, b, c = size
    if kind == "sphere":
        return trimesh.creation.icosphere(radius=a)
    if kind == "capsule":
        return trimesh.creation.capsule(height=2 * b, radius=a)
    if kind == "ellipsoid":
        return trimesh.creation.icosphere().apply_scale((a, b, c))
    if kind == "cylinder":
        return trimesh.creation.cylinder(radius=a, height=2 * b)
    if kind == "box":
        return trimesh.creation.box(extents=(2 * a, 2 * b, 2 * c))
    return trimesh.convex.convex_hull(hull)


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"
    hull = np.random.default_rng(0).normal(size=(30, 3)) * 0.04

    # --- geoms: every shape on frame 0 (row 2k) and again on frame 1 (row 2k + 1); a pair picks one of each ---
    kinds = list(SHAPES)
    scene = WarpScene(device=device)
    for kind in kinds:
        scene.add(kind, [trimesh.convex.convex_hull(hull)] * 2 if kind == "mesh" else [SHAPES[kind]] * 2, frames=[0, 1])
    # each primitive against its copy 12 cm along x (axes as at the start): the gap is 12 cm less its x extent
    T_world_frame = wp.array([[[-0.06, 0, 0.2, 1, 0, 0, 0], [0.06, 0, 0.2, 1, 0, 0, 0]]], dtype=wp_vec7, device=device)
    pairs = wp.array([[2 * k, 2 * k + 1] for k in range(5)], dtype=wp.int32, device=device)
    dist = scene.collide(T_world_frame, pairs, margin=1.0)[0].numpy()[0]
    assert np.abs(dist - [0.12 - 2 * SHAPES[k][0] for k in kinds[:5]]).max() < 1e-4, f"distances {dist.round(4)} m"

    # --- viewer ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=1, height=1)
    frames, pickers = [], []
    for side, (position, kind) in enumerate([((-0.06, 0.0, 0.2), "box"), ((0.06, 0.0, 0.2), "mesh")]):
        frames.append(server.scene.add_transform_controls(f"/frame{side}", scale=0.15, position=position))
        pickers.append(server.gui.add_dropdown(f"Shape {side}", kinds, initial_value=kind))
    distance_gui = server.gui.add_number("Distance (m)", 0.0, disabled=True)
    points = [server.scene.add_icosphere(f"/point{side}", radius=0.006) for side in range(2)]
    link = server.scene.add_spline_catmull_rom("/link", np.zeros((2, 3), np.float32))
    shown = [-1, -1]  # the shape each frame shows

    while True:
        # --- collide the picked pair at the frames' poses ---
        picked = [kinds.index(picker.value) for picker in pickers]
        for side in range(2):
            if shown[side] != picked[side]:
                mesh = shape_mesh(kinds[picked[side]], SHAPES[kinds[picked[side]]], hull)
                server.scene.add_mesh_simple(f"/frame{side}/shape", mesh.vertices, mesh.faces, opacity=0.6)
                shown[side] = picked[side]
        T_world_frame = np.array([[*frame.position, *frame.wxyz] for frame in frames], np.float32)[None]
        pair = wp.array([[2 * picked[0], 2 * picked[1] + 1]], dtype=wp.int32, device=device)
        dist, x1, x2, _ = scene.collide(wp.array(T_world_frame, dtype=wp_vec7, device=device), pair, margin=1.0)
        dist, x1, x2 = float(dist.numpy()[0, 0]), x1.numpy()[0, 0], x2.numpy()[0, 0]
        color = (220, 80, 80) if dist < 0 else (80, 200, 120)
        with server.atomic():
            distance_gui.value = round(dist, 4)
            for point, x in zip(points, (x1, x2)):
                point.position, point.color = tuple(x), color
            link.positions, link.color = np.stack([x1, x2]), color
        time.sleep(0.01)


if __name__ == "__main__":
    main()
