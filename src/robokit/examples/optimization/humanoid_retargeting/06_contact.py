# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[pt-cu126]"]  # torch: OMOMO's InterMimic clips
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Contact retargeting example: OMOMO human+box clip -> G1 with contacts preserved (OmniRetarget-style)."""

import time

import numpy as np
import trimesh
import viser
import warp as wp

from robokit.assets.datasets import omomo
from robokit.assets.robots.humanoids import unitree_g1
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.loaders import load_omomo_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction
from robokit.utils.visualize_utils import ViserBatchUrdf
from robokit.xform.numpy import quaternion_apply, quaternion_invert


CLIP = "sub3_largebox_003"
FPS = 30.0


def main():
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- assets: fetch only this clip, its object mesh, and the height table ---
    robot = g1_interaction.load_robot(load_meshes=True)
    T_world_human, T_world_object_vec7, _, interaction_scale = load_omomo_clip(
        str(omomo.clip_path(CLIP)),
        str(omomo.height_dict_path()),
        CLIP.split("_", maxsplit=1)[0],
        g1_interaction.human_joint_names,
        robot_height=unitree_g1.HEIGHT,
    )
    box_path = str(omomo.mesh_path(CLIP.split("_")[1]))
    box = trimesh.load(box_path, force="mesh")
    assert isinstance(box, trimesh.Trimesh)
    box.apply_scale(interaction_scale)
    interaction_points, _ = trimesh.sample.sample_surface_even(box, 100, seed=42)
    identity = wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
    scene = WarpScene(1, device).add("mesh", [box], poses=identity).add("plane")
    retargeter = HumanoidRetargeterOnline(g1_interaction, robot=robot, scene=scene, device=device)

    # --- retargeting: interaction-mesh solve over the whole clip (~20 s on a modern GPU) ---
    t0 = time.time()
    qpos = retargeter.solve_interaction_numpy(T_world_human, interaction_points, T_world_object_vec7)
    print(f"solved {qpos.shape[0]} frames in {time.time() - t0:.1f}s")
    ndof = robot.spec.num_actuated_joints

    # --- check: over the clip, no robot collision sphere sinks into the box ---
    links = robot.spec.collision_spheres_link_indices
    T_world_link = robot.forward_kinematics_numpy(qpos[:, 7:], qpos[:, :7])[:, links]
    centers = T_world_link[..., :3] + quaternion_apply(T_world_link[..., 3:], robot.spec.local_collision_sphere_centers)
    centers_box = quaternion_apply(
        quaternion_invert(T_world_object_vec7[:, None, 3:]), centers - T_world_object_vec7[:, None, :3]
    )
    sdf = WarpScene(1, device).add("mesh", [box]).query_sdf(centers_box, distance_only=True).numpy()
    depth = (robot.spec.collision_sphere_radii - sdf.reshape(centers_box.shape[:2])).max()
    assert depth < 0.03, f"robot {depth:.3g} m deep in the box"

    # --- viewer: robot + moving box playback ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=6, height=6)
    robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
    box_handle = server.scene.add_mesh_trimesh("/object", box)
    frame_slider = server.gui.add_slider("frame", min=0, max=qpos.shape[0] - 1, step=1, initial_value=0)
    playing = server.gui.add_checkbox("play", True)
    while True:
        if playing.value:
            frame_slider.value = (frame_slider.value + 1) % qpos.shape[0]
        i = frame_slider.value
        with server.atomic():
            robot_viz.update_cfg(qpos[i : i + 1, 7 : 7 + ndof], T_world_base=qpos[i : i + 1, :7])
            box_handle.position = T_world_object_vec7[i, :3]
            box_handle.wxyz = T_world_object_vec7[i, 3:]
        time.sleep(1.0 / FPS)


if __name__ == "__main__":
    main()
