"""Batch offline retargeting example: every GigaHands right hand onto the Shadow hand in one solve, four browsed."""

import time

import numpy as np
import viser
import warp as wp
from viser.extras import ViserUrdf

from robokit.assets.datasets import gigahands
from robokit.assets.robots.end_effectors import shadow_hand
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.hand_retargeting.presets.shadow import offline, spec
from robokit.robo import Robot


NUM_CLIPS = 4  # shown in the viewer


def main() -> None:
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- every right hand: keypoints and wrist rotations (the first run downloads the release's hand poses) ---
    clips = [gigahands.load_clip(name, device=device)[0]["right"] for name in gigahands.clip_names()]
    frames = sum(len(clip["keypoints"]) for clip in clips)
    print(f"loaded {len(clips)} clips, {frames:,} frames")

    # --- retargeting: every clip at once ---
    robot = Robot.load(str(shadow_hand.URDF_PATH_RIGHT))
    retargeter = HandRetargeterOffline(offline, robot, spec, device=device)
    points, quats = [clip["keypoints"] for clip in clips], [clip["q_wxyz_world_wrist"] for clip in clips]
    retargeter.solve_clips(points, quats)  # the first call pays one-time costs
    t0 = time.time()
    results = retargeter.solve_clips(points, quats)
    seconds = time.time() - t0
    print(f"solve {seconds:.3f} s ({frames / seconds / 1e6:.1f}M FPS)")

    # --- viewer: the first clips side by side ---
    num_frames = min(len(result) for result in results[:NUM_CLIPS])
    packed = np.stack([result[:num_frames] for result in results[:NUM_CLIPS]])
    keypoints = np.stack([clips[i]["keypoints"][:num_frames] for i in range(NUM_CLIPS)])
    T_world_base, q = packed[..., :7], packed[..., 7:]
    offset = -T_world_base[:, 0, :3]  # each clip's first base at x = 0, 0.3, 0.6, ...
    offset[:, 0] += np.arange(NUM_CLIPS) * 0.3

    server = viser.ViserServer()
    server.scene.set_up_direction("+y")  # GigaHands' world up
    robot_frames = [server.scene.add_frame(f"/hands/robot_{i}", show_axes=False) for i in range(NUM_CLIPS)]
    urdf_visualizers = [
        ViserUrdf(server, shadow_hand.URDF_PATH_RIGHT, root_node_name=f"/hands/robot_{i}") for i in range(NUM_CLIPS)
    ]
    humans = [
        server.scene.add_point_cloud(
            f"/hands/human_{i}", keypoints[i, 0] + offset[i], colors=(120, 200, 130), point_size=0.008
        )
        for i in range(NUM_CLIPS)
    ]
    playing = server.gui.add_checkbox("Play", True)
    frame_slider = server.gui.add_slider("Frame", 0, num_frames - 1, 1, 0)

    while True:
        if playing.value:
            frame_slider.value = (frame_slider.value + 1) % num_frames
        frame_index = frame_slider.value
        T_display_base = T_world_base[:, frame_index].copy()
        T_display_base[:, :3] += offset
        with server.atomic():
            for i in range(NUM_CLIPS):
                robot_frames[i].position = T_display_base[i, :3]
                robot_frames[i].wxyz = T_display_base[i, 3:]
                urdf_visualizers[i].update_cfg(q[i, frame_index])
                humans[i].points = keypoints[i, frame_index] + offset[i]
        time.sleep(0.03)


if __name__ == "__main__":
    main()
