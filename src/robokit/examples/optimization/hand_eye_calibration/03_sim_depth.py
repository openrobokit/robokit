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
"""Depth-only hand-eye calibration example."""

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

    # --- data: baked ManiSkill StackCube-v1 samples with robot-only depth (0 = invalid) ---
    root = fetch(["calibration/**"])
    data = np.load(root / "calibration" / "maniskill_stackcube.npz")
    robot = Robot.load(str(root / str(data["urdf"])), load_meshes=True)
    depths, q, intrinsic, initial, gt = (
        torch.from_numpy(np.float32(data[k])).cuda()
        for k in ("depths", "q", "intrinsic", "initial_extrinsic", "gt_extrinsic")
    )
    H, W = depths.shape[1:]

    # --- solve from depth alone: the depth term is active on every level ---
    hec = HandEyeCalibrator(presets.depth, robot, camera_intrinsic=intrinsic, height=H, width=W)
    predicted = hec.solve(initial, target_depths=depths[:SAMPLES], q=q[:SAMPLES])
    print(f"Predicted camera extrinsic (OpenCV T_camera_base):\n{predicted.cpu().numpy()!r}")
    err = torch.linalg.inv(gt) @ predicted  # identity when exact
    axis_angle = quaternion_to_axis_angle(matrix_to_quaternion(err[:3, :3]))
    mm, deg = float(err[:3, 3].norm()) * 1000, float(axis_angle.norm().rad2deg())
    assert mm < 2.0, f"extrinsic error {mm:.3g} mm"
    assert deg < 0.1, f"extrinsic error {deg:.3g} deg"

    # --- overlay the first held-out sample under each extrinsic ---
    extrinsics = {"Initial": initial, "Predicted": predicted, "Ground Truth": gt}
    rendered = {
        label: compute_robot_masks(robot, q[SAMPLES : SAMPLES + 1], intrinsic, ext, H, W)
        for label, ext in extrinsics.items()
    }
    fig, axes = plt.subplots(1, 3, figsize=(21, 8))
    for ax, (label, m) in zip(axes, rendered.items()):
        overlay = data["rgb"][SAMPLES].copy()
        overlay[m[0].cpu().numpy() > 0] //= 4
        ax.imshow(overlay)
        ax.set_title(label)
        ax.axis("off")
    out_path = RUNS_DIR / "03_sim_depth.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Overlay saved to {out_path}")


if __name__ == "__main__":
    main()
