"""Terrain contact retargeting example: mocap climbing clip -> G1 over scaled boxes (OmniRetarget-style)."""

import glob
import time

import numpy as np
import trimesh
import viser
import warp as wp

from robokit.assets.datasets import climb
from robokit.assets.robots.humanoids import unitree_g1
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.loaders import load_mocap_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_climb
from robokit.utils.visualize_utils import ViserBatchUrdf
from robokit.xform.numpy import quaternion_apply


CLIP = "mocap_climb_seq_0"
FPS = 30.0


def main():
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- assets: fetch only this climbing sequence (mocap .npy + its box terrain) ---
    ref = climb.sequence_dir(CLIP)
    robot = g1_climb.load_robot(load_meshes=True)
    T_world_human, _, interaction_scale = load_mocap_clip(
        glob.glob(str(ref / "*.npy"))[0], g1_climb.human_joint_names, robot_height=unitree_g1.HEIGHT
    )
    terrain_path = str(ref / "multi_boxes.obj")
    terrain = trimesh.load(terrain_path, force="mesh")
    assert isinstance(terrain, trimesh.Trimesh)
    terrain.apply_scale(interaction_scale)
    interaction_points, _ = trimesh.sample.sample_surface_even(terrain, 100, seed=42)
    scene = WarpScene(1, device).add("mesh", [terrain]).add("plane")
    retargeter = HumanoidRetargeterOnline(g1_climb, robot=robot, scene=scene, device=device)

    # --- retargeting: interaction-mesh solve; the terrain is static and welded into the scene (~1 min on GPU) ---
    t0 = time.time()
    T_world_terrain = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    qpos = retargeter.solve_interaction_numpy(T_world_human, interaction_points, T_world_terrain)
    print(f"solved {qpos.shape[0]} frames in {time.time() - t0:.1f}s")
    ndof = robot.spec.num_actuated_joints

    # --- check: over the clip, no robot collision sphere sinks into the terrain or the floor ---
    links = robot.spec.collision_spheres_link_indices
    T_world_link = robot.forward_kinematics_numpy(qpos[:, 7:], qpos[:, :7])[:, links]
    centers = T_world_link[..., :3] + quaternion_apply(T_world_link[..., 3:], robot.spec.local_collision_sphere_centers)
    sdf = scene.query_sdf(centers, distance_only=True).numpy().reshape(centers.shape[:2])
    depth = (robot.spec.collision_sphere_radii - sdf).max()
    assert depth < 0.03, f"robot {depth:.3g} m deep in the terrain"

    # --- viewer: robot + static terrain (scaled to the clip like the solver does) ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=10, height=10)
    robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
    server.scene.add_mesh_trimesh("/terrain", terrain)
    frame_slider = server.gui.add_slider("frame", min=0, max=qpos.shape[0] - 1, step=1, initial_value=0)
    playing = server.gui.add_checkbox("play", True)
    while True:
        if playing.value:
            frame_slider.value = (frame_slider.value + 1) % qpos.shape[0]
        i = frame_slider.value
        robot_viz.update_cfg(qpos[i : i + 1, 7 : 7 + ndof], T_world_base=qpos[i : i + 1, :7])
        time.sleep(1.0 / FPS)


if __name__ == "__main__":
    main()
