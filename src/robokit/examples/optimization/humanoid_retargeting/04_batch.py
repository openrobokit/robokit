"""Batch offline retargeting example: all of LAFAN1 (77 BVH clips) onto the G1 in one solve, saved, then browsed.

Usage:
    uv run src/robokit/examples/optimization/humanoid_retargeting/04_batch.py
    uv run src/robokit/examples/optimization/humanoid_retargeting/04_batch.py --trajectory  # first 8 clips, one solve
"""

import time

import numpy as np
import tyro
import viser
import warp as wp
import yourdfpy
from viser.extras import ViserUrdf

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import lafan1
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline, HumanoidTrajectoryRetargeter
from robokit.helpers.humanoid_retargeting.loaders import load_bvh_motion
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_lafan1, g1_lafan1_trajectory
from robokit.utils.padding_utils import pad_clips, unpad
from robokit.utils.warp_utils import wp_vec7


OUT_DIR = RUNS_DIR / "humanoid_retargeting/lafan1_g1"
FPS = 30.0


def main(trajectory: bool = False) -> None:
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- motions: LAFAN1's BVH clips (downloaded once) -> ordered transform arrays ---
    robot = g1_lafan1.load_robot()
    if trajectory:  # the whole-clip objective's defaults, on the same links
        retargeter = HumanoidTrajectoryRetargeter(g1_lafan1_trajectory, robot, device)
    else:  # the G1 preset for LAFAN1's BVH joints
        retargeter = HumanoidRetargeterOffline(g1_lafan1, robot, device)
    paths = sorted(lafan1.bvh_dir().glob("*.bvh"))
    if trajectory:  # its memory grows with every padded frame: all 77 clips pass 48 GB, the first 8 fit
        paths = paths[:8]
    clips = [load_bvh_motion(path, retargeter.human_joint_names)[0] for path in paths]
    frames = sum(map(len, clips))
    print(f"loaded {len(clips)} clips, {frames:,} frames")

    # --- retargeting: every clip at once, padded to the longest (padding costs no solve time) ---
    padded, lengths = pad_clips(clips)
    retargeter.warmup(len(clips), padded.shape[1], lengths)  # builds and captures the solve for these lengths
    T_world_human = wp.from_numpy(padded, dtype=wp_vec7, device=device)
    valid_lengths = wp.from_numpy(lengths, dtype=wp.int32, device=device)
    shape = (*padded.shape[:2], 7 + robot.spec.num_actuated_joints)
    q_host = wp.empty(shape, device="cpu", pinned=device != "cpu")  # pinned: full-speed copies
    wp.copy(q_host, retargeter.solve(T_world_human, valid_lengths))  # the first call pays one-time costs
    wp.synchronize()
    t0 = time.time()
    wp.copy(q_host, retargeter.solve(T_world_human, valid_lengths))  # the Warp API: no per-call allocation
    wp.synchronize()
    seconds = time.time() - t0
    print(f"solve {seconds:.3f} s ({frames / seconds / 1e6:.1f}M FPS)")
    qpos = unpad(q_host.numpy(), lengths)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, q in zip(paths, qpos):
        np.savez(OUT_DIR / f"{path.stem}.npz", qpos=q)  # [x, y, z, qw, qx, qy, qz, 29 joints] per frame
    print(f"saved {len(paths)} clips to {OUT_DIR}")

    # --- viewer: one robot, any clip from the dropdown ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=10, height=10)
    base_frame = server.scene.add_frame("/robot", show_axes=False)
    urdf_vis = ViserUrdf(server, yourdfpy.URDF.load(str(g1_lafan1.urdf_path)), root_node_name="/robot")
    clip = server.gui.add_dropdown("clip", options=[path.stem for path in paths])
    frame_slider = server.gui.add_slider("frame", min=0, max=len(qpos[0]) - 1, step=1, initial_value=0)
    playing = server.gui.add_checkbox("play", True)

    @clip.on_update
    def _(_):
        frame_slider.value = 0
        frame_slider.max = len(qpos[clip.options.index(clip.value)]) - 1

    while True:
        q_clip = qpos[clip.options.index(clip.value)]
        if playing.value:
            frame_slider.value = (frame_slider.value + 1) % len(q_clip)
        q = q_clip[min(frame_slider.value, len(q_clip) - 1)]
        with server.atomic():
            base_frame.position, base_frame.wxyz = q[:3], q[3:7]
            urdf_vis.update_cfg(q[7:])
        time.sleep(1.0 / FPS)


if __name__ == "__main__":
    tyro.cli(main)
