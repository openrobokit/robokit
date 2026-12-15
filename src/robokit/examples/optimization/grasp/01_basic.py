# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Optimize xHand grasps on a mesh with LM, redrawing contacts every 8 iterations, then slide through them in viser."""

import time

import numpy as np
import torch
import trimesh
import viser
import warp as wp
import yourdfpy
from viser.extras import ViserUrdf

from robokit.assets.robots.end_effectors import xhand
from robokit.geom import WarpScene
from robokit.helpers.grasp import GraspOptimizer, presets
from robokit.robo.robot import Robot
from robokit.utils.ee_coord_utils import OPENGL_HAND_COORD_SPEC, ee_coord_conversion
from robokit.xform.numpy import pose7_to_tf_mat
from robokit.xform.utils import look_at_rotation
from robokit.xform.warp.torch_wrappers import matrix_to_quaternion


NUM_GRASPS = 32


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"
    torch_device = torch.device(device)

    robot = Robot.load(
        xhand.URDF_GLB_PATH_RIGHT,
        load_meshes=True,
        load_collision_spheres=True,
        collision_spheres_path=xhand.COLLISION_SPHERE_PATH_RIGHT,
        self_collision_ignore_path=xhand.SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT,
    )

    # --- scene: one graspable mesh at the origin ---
    mesh = trimesh.creation.cylinder(radius=0.035, height=0.19)
    scene_offsets = np.array([0, 1], np.int32)
    target_scene = WarpScene(1, device).add("mesh", [mesh])

    # --- init: sample points around the mesh, back off along the surface normal, point the palm inwards ---
    query = wp.from_numpy(
        (np.random.default_rng(0).random((NUM_GRASPS, 3), dtype=np.float32) * 2.0 - 1.0) * 0.15,
        dtype=wp.vec3,
        device=device,
    )
    _, _, closest = target_scene.query_sdf(query, wp.from_numpy(scene_offsets, dtype=wp.int32, device=device))
    closest = wp.to_torch(closest)
    approach_dir = torch.nn.functional.normalize(wp.to_torch(query) - closest, dim=-1)
    tl = closest + approach_dir * torch.empty(NUM_GRASPS, 1, device=torch_device).uniform_(0.13, 0.20)
    rot = look_at_rotation(tl, closest, torch.tensor([0.0, 0.0, 1.0], device=torch_device)) @ ee_coord_conversion(
        xhand.BASE_LINK_COORD_SPEC_RIGHT, OPENGL_HAND_COORD_SPEC, return_tensors="pt"
    ).to(torch_device)
    init_base = torch.cat([tl, matrix_to_quaternion(rot)], dim=-1)
    init_q = torch.full((NUM_GRASPS, robot.num_actuated_joints), 0.1, device=torch_device)

    # --- optimize: LM, redrawing the contacts every 8 iterations ---
    optimizer = GraspOptimizer(presets.lm, robot, xhand.CONTACT_POINTS_PATH_RIGHT, target_scene)
    start = time.perf_counter()
    q, base, costs = optimizer.solve_torch(init_q, init_base)
    cost = costs.mean().item()  # waits for the solve
    print(f"{NUM_GRASPS} grasps in {time.perf_counter() - start:.2f}s, mean cost {cost:.3f}")
    assert cost < 8.0, f"mean cost {cost:.3g}"  # ~70-80 after one iteration
    q, base_mat = q.cpu().numpy(), pose7_to_tf_mat(base.cpu().numpy())

    # --- viewer: slide through the optimized grasps ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=0.5, height=0.5)
    server.scene.add_mesh_trimesh("/object", mesh)
    base_frame = server.scene.add_frame("/robot_base", show_axes=False)
    urdf_vis = ViserUrdf(server, yourdfpy.URDF.load(str(xhand.URDF_GLB_PATH_RIGHT)), root_node_name="/robot_base")
    slider = server.gui.add_slider("Grasp", 0, NUM_GRASPS - 1, 1, 0)

    def show(_=None):
        idx = int(slider.value)
        with server.atomic():
            base_frame.position = base_mat[idx, :3, 3]
            base_frame.wxyz = trimesh.transformations.quaternion_from_matrix(base_mat[idx])
            urdf_vis.update_cfg(q[idx])

    slider.on_update(show)
    show()
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
