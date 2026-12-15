"""Offline xArm7-XHand contact retargeting around an object mesh."""

import time

import numpy as np
import viser
import warp as wp

from robokit.assets.robots.assembly import xarm7_xhand
from robokit.geom import WarpScene
from robokit.helpers.hand_retargeting import HandTrajectoryRetargeter, solve_object_contact
from robokit.helpers.hand_retargeting.dexycb_utils import load_dexycb_grasp
from robokit.helpers.hand_retargeting.presets.xarm7_xhand import spec, trajectory_contact, trajectory_refine
from robokit.robo import Robot
from robokit.utils.visualize_utils import ViserBatchUrdf


T_WORLD_BASE = np.array([0.9, 0.9, 0.0, 0.70710678, 0.0, 0.0, -0.70710678], np.float32)


def main() -> None:
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    robot = Robot.load(
        str(xarm7_xhand.URDF_PATH),
        load_meshes=True,
        load_collision_spheres=True,
        collision_spheres_path=xarm7_xhand.COLLISION_SPHERE_PATH,
    )
    # --- contact retargeting: fingertip contacts on the object tracked, then refined on its surface ---
    data = load_dexycb_grasp(0, device=device)
    object_pos, object_quat_wxyz = data["object_pos"], data["object_quat_wxyz"]
    num_frames = len(data["keypoints"])
    identity = wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
    scene = WarpScene(1, device).add("mesh", [data["object_mesh"]], poses=identity)
    direct = HandTrajectoryRetargeter(trajectory_contact, robot, spec, device=device)
    refine = HandTrajectoryRetargeter(trajectory_refine, robot, spec, scene=scene, device=device)
    T_world_object = np.concatenate([object_pos, object_quat_wxyz], axis=-1)[None]
    result = solve_object_contact(direct, refine, data["keypoints"][None], T_world_object, T_WORLD_BASE)
    qpos, contact_mask, contact_points_world = result["qpos"][0], result["contact_mask"][0], result["contact_points"][0]
    print(f"contact retargeting of {num_frames} frames ({int(contact_mask.any(1).sum())} touching)")
    assert result["contact_error"] < 0.02, f"contact error {result['contact_error']:.3g} m"

    # --- viewer: robot, object, captured hand and contact targets (green) while in contact ---
    num_dofs = robot.num_actuated_joints
    server = viser.ViserServer()
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/ground", width=6, height=6)
    robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
    mesh = data["object_mesh"]
    obj = server.scene.add_mesh_simple("/object", mesh.vertices, mesh.faces, color=(230, 130, 40))
    hand = server.scene.add_mesh_simple(
        "/human", data["mano_vertices"][0], data["mano_faces"], color=(120, 200, 130), opacity=0.35
    )
    targets = [
        server.scene.add_icosphere(f"/contacts/target_{i}", radius=0.004, color=(40, 220, 80))
        for i in range(contact_points_world.shape[1])
    ]
    playing = server.gui.add_checkbox("Play", True)
    frame_slider = server.gui.add_slider("Frame", min=0, max=num_frames - 1, step=1, initial_value=0)

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = qpos[0, :3] + np.array([2.0, -3.0, 2.0])  # (look_at last: moving the camera moves it)
        client.camera.look_at = qpos[0, :3] + np.array([0.0, 0.0, 0.5])

    while True:
        f = int(frame_slider.value)
        with server.atomic(), wp.ScopedDevice("cpu"):
            robot_viz.update_cfg(qpos[f : f + 1, 7 : 7 + num_dofs], qpos[f : f + 1, :7])
            obj.position, obj.wxyz = object_pos[f], object_quat_wxyz[f]
            hand.vertices = data["mano_vertices"][f]
            for i, handle in enumerate(targets):
                handle.position, handle.visible = contact_points_world[f, i], bool(contact_mask[f, i])
        time.sleep(1.0 / 30.0)  # (DexYCB's rate)
        if playing.value:
            frame_slider.value = (f + 1) % num_frames


if __name__ == "__main__":
    main()
