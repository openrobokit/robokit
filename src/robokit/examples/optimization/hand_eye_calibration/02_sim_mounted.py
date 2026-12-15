# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "robokit",
#   "torch==2.11.0",
#   "nvdiffrast==0.3.3+pt2.11.0cu126",
#   "warp-lang==1.13.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [[tool.uv.index]]
# name = "torch-packages-builder"
# url = "https://jianglongye.github.io/torch_packages_builder"
# explicit = true
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# torch = { index = "pytorch-cu126" }
# nvdiffrast = { index = "torch-packages-builder" }
# ///
# pyright: reportMissingImports=false
"""Mounted-camera hand-eye calibration example: solve T_camera_mount for a camera on a moving mount."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import warp as wp

from robokit.assets import RUNS_DIR, fetch
from robokit.helpers.hand_eye_calibration import HandEyeCalibrator, compute_robot_masks, presets
from robokit.robo import Robot
from robokit.xform.warp.torch_wrappers import matrix_to_quaternion, quaternion_to_axis_angle


SAMPLES = 10  # solve on the first 10 samples; overlay the held-out rest


def main():
    wp.init()

    # --- data: baked ManiSkill SO100GraspCube-v1 samples (camera on a moving mount) ---
    root = fetch(["calibration/**"])
    data = np.load(root / "calibration" / "maniskill_so100_mounted.npz")
    robot = Robot.load(str(root / str(data["urdf"])), load_meshes=True)
    masks, q, T_mount_base, intrinsic, initial, gt = (
        torch.from_numpy(np.float32(data[k])).cuda()
        for k in ("masks", "q", "T_mount_base", "intrinsic", "initial_extrinsic", "gt_extrinsic")
    )
    H, W = masks.shape[1:]

    # --- solve in the mount frame: per-sample T_mount_base moves link poses into it ---
    hec = HandEyeCalibrator(presets.rgb, robot, camera_intrinsic=intrinsic, height=H, width=W)
    predicted = hec.solve(initial, target_masks=masks[:SAMPLES], q=q[:SAMPLES], T_mount_base=T_mount_base[:SAMPLES])
    print(f"Predicted extrinsic (OpenCV T_camera_mount):\n{predicted.cpu().numpy()!r}")
    err = torch.linalg.inv(gt) @ predicted  # identity when exact
    axis_angle = quaternion_to_axis_angle(matrix_to_quaternion(err[:3, :3]))
    mm, deg = float(err[:3, 3].norm()) * 1000, float(axis_angle.norm().rad2deg())
    assert mm < 2.0, f"extrinsic error {mm:.3g} mm"
    assert deg < 0.1, f"extrinsic error {deg:.3g} deg"

    # --- overlay the first held-out sample under each extrinsic ---
    extrinsics = {"Initial": initial, "Predicted": predicted, "Ground Truth": gt}
    rendered = {
        label: compute_robot_masks(
            robot, q[SAMPLES : SAMPLES + 1], intrinsic, ext, H, W, T_mount_base[SAMPLES : SAMPLES + 1]
        )
        for label, ext in extrinsics.items()
    }
    fig, axes = plt.subplots(1, 3, figsize=(21, 8))
    for ax, (label, m) in zip(axes, rendered.items()):
        overlay = data["rgb"][SAMPLES].copy()
        overlay[m[0].cpu().numpy() > 0] //= 4
        ax.imshow(overlay)
        ax.set_title(label)
        ax.axis("off")
    out_path = RUNS_DIR / "02_sim_mounted.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Overlay saved to {out_path}")


if __name__ == "__main__":
    main()
