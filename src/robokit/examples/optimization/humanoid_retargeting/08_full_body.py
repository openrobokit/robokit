# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Retarget one ParaHome clip onto G1 with Inspire hands; example 10 batches the dataset."""

import time

import numpy as np
import viser
import warp as wp

from robokit.helpers.full_body_retargeting import FullBodyRetargeter, find_intervals, load_clip, solve_grasp_refine
from robokit.utils.visualize_utils import ViserBatchUrdf


SEQUENCE = "s1"
INTERVAL = 2  # "Put pot on gas stove": both hands grasp the pot


def main() -> None:
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- clip ---
    interval = find_intervals("parahome", SEQUENCE)[INTERVAL]
    clip = load_clip(interval, device=device)
    print(f"retargeting {SEQUENCE}[{INTERVAL}] {interval.label} ({clip.num_frames} frames)")

    # --- retargeting: one held grasp per sustained contact run ---
    retargeter = FullBodyRetargeter(device=device, load_meshes=True)
    start = time.time()
    result = solve_grasp_refine(clip, retargeter)
    qpos = result.qpos
    print(f"solved {qpos.shape[0]} frames in {time.time() - start:.1f}s")

    # --- viewer: robot, objects, contact targets (green) and pads (purple) while in contact ---
    robot, num_dofs = retargeter.body_robot, retargeter.body_robot.num_actuated_joints
    meshes = {hand.object_name: hand.object_mesh for hand in clip.hands.values() if hand.object_mesh is not None}
    T_world_object = qpos[:, 7 + num_dofs :].reshape(len(qpos), -1, 7)
    points = [np.concatenate(list(tracks.values()), axis=1) for tracks in (result.targets_world, result.contacts_world)]
    mask = np.concatenate(list(result.contact_masks.values()), axis=1)

    # --- check: while a grasp is held, the hand pads reach their contact targets ---
    error = np.linalg.norm(points[1] - points[0], axis=-1)[mask]
    assert error.mean() < 0.01, f"contact error {error.mean():.3g} m"

    server = viser.ViserServer()
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/ground", width=6, height=6)
    robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
    objects = [
        server.scene.add_mesh_simple(f"/objects/{i}", meshes[name].vertices, meshes[name].faces, color=(230, 130, 40))
        for i, name in enumerate(clip.object_names)
    ]
    spheres = [
        [server.scene.add_icosphere(f"/contacts/{kind}_{i}", radius=r, color=c) for i in range(p.shape[1])]
        for kind, r, c, p in (("target", 0.004, (40, 220, 80), points[0]), ("pad", 0.0028, (190, 50, 230), points[1]))
    ]
    playing = server.gui.add_checkbox("Play", True)
    frame_slider = server.gui.add_slider("Frame", min=0, max=len(qpos) - 1, step=1, initial_value=0)

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = qpos[0, :3] + np.array([2.0, -3.0, 2.0])  # (look_at last: moving the camera moves it)
        client.camera.look_at = qpos[0, :3] + np.array([0.0, 0.0, 0.5])

    while True:
        f = int(frame_slider.value)
        with server.atomic(), wp.ScopedDevice("cpu"):
            robot_viz.update_cfg(qpos[f : f + 1, 7 : 7 + num_dofs], qpos[f : f + 1, :7])
            for i, handle in enumerate(objects):
                handle.position, handle.wxyz = T_world_object[f, i, :3], T_world_object[f, i, 3:]
            for handles, track in zip(spheres, points):
                for i, handle in enumerate(handles):
                    handle.position, handle.visible = track[f, i], bool(mask[f, i])
        time.sleep(1.0 / clip.fps)
        if playing.value:
            frame_slider.value = (f + 1) % len(qpos)


if __name__ == "__main__":
    main()
