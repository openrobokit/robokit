"""Floor-collision humanoid retargeting example: penalize foot-ground penetration."""

import time

import numpy as np
import viser
import warp as wp
import yourdfpy
from viser.extras import ViserUrdf

from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.loaders import fetch_smplx_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online_floor


MOTION = "datasets/sfu/0005/0005_2FeetJump001_poses.npz"


def main():
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- retargeting: caller owns the floor scene; the preset's collision term keeps the feet out of it ---
    config = g1_smplx_online_floor
    robot = config.load_robot()
    scene = WarpScene(1, device).add("plane")
    helper = HumanoidRetargeterOnline(config, device=device, robot=robot, scene=scene)

    # --- motion: SMPL-X clip -> ordered per-frame human transforms ---
    smplx, T_world_human, fps = fetch_smplx_clip(MOTION, helper.human_joint_names)
    human_heights = np.array([smplx.human_height], dtype=np.float32)
    helper.warmup(1)
    helper.solve_numpy(T_world_human[None, 0], human_heights)  # warm up the CUDA graph
    helper.reset()

    # --- check: over the clip, the soles never sink into the floor ---
    qpos = np.stack([helper.solve_numpy(frame[None], human_heights)[0] for frame in T_world_human])
    soles = [i for i, name in enumerate(robot.spec.link_names) if "ankle_roll_sphere" in name]
    height = robot.forward_kinematics_numpy(qpos[:, 7:], qpos[:, :7])[:, soles, 2].min()
    assert height > -0.05, f"soles {-height:.3g} m under the floor"
    helper.reset()

    # --- viewer ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=4, height=4)
    base = server.scene.add_frame("/robot", show_axes=False)
    urdf_vis = ViserUrdf(server, yourdfpy.URDF.load(str(config.urdf_path)), root_node_name="/robot")
    keypoints = [
        server.scene.add_icosphere(f"/human/{name}", radius=0.02, color=(255, 60, 60))
        for name in helper.human_joint_names
    ]
    timing = server.gui.add_number("Retarget (ms)", 0.001, disabled=True)

    i = 0
    while True:
        # --- retargeting: one frame per loop ---
        t0 = time.time()
        qpos = helper.solve_numpy(T_world_human[None, i], human_heights)[0]
        timing.value = 0.99 * timing.value + 0.01 * (time.time() - t0) * 1000

        # --- viewer: visualize the result ---
        with server.atomic():
            base.position, base.wxyz = qpos[:3], qpos[3:7]
            urdf_vis.update_cfg(qpos[7:])
            for j, handle in enumerate(keypoints):
                handle.position = T_world_human[i, j, :3]
        i = (i + 1) % len(T_world_human)
        if i == 0:
            helper.reset()
        time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))


if __name__ == "__main__":
    main()
