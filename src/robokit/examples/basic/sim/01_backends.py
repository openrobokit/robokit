# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["robokit[mjwarp,newton,physx,ovrtx,pt-cu126]", "opencv-python-headless"]
#
# [tool.uv]  # ovrtx needs CUPTI 12.8, not torch cu126's 12.6, or Warp's graphs crash (as in pyproject.toml)
# override-dependencies = ["nvidia-cuda-cupti-cu12==12.8.90"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""Tasks driven by the same sine actions on each physics backend, drawn by each renderer: one video, a tile per run.

Usage:
    uv run src/robokit/examples/basic/sim/01_backends.py
    uv run src/robokit/examples/basic/sim/01_backends.py --tasks cartpole pick --renderers mujoco ovrtx
"""

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import tyro

from robokit.assets import RUNS_DIR
from robokit.env import Env
from robokit.sim import RenderConfig
from robokit.tasks.classic_control.cartpole_swingup import SWINGUP
from robokit.tasks.gripper.panda_pick import PANDA_PICK


# each task's config and camera `T_world_cam`: in front of the robot, looking along +y (its -z; the arm's 15 deg down)
TASKS = {
    "cartpole": (SWINGUP, (0, -2.5, 1, 0.7071, 0.7071, 0, 0)),
    "pick": (PANDA_PICK, (0.35, -1.0, 0.6, 0.7934, 0.6088, 0, 0)),
}


@dataclass
class Args:
    tasks: Tuple[str, ...] = ("cartpole",)
    """`cartpole` (a cart pushes a pole) or `pick` (a Franka Panda by a cube): a pair of video rows each."""
    physics: Tuple[str, ...] = ("mjwarp", "mujoco", "newton", "physx")
    """The physics backends (`robokit.sim.BACKENDS`), one video column each."""
    renderers: Tuple[str, ...] = ("mujoco",)
    """`mujoco` (fast, plain) or `ovrtx` (RTX path tracing), a video row each per task."""
    seconds: float = 5.0
    fps: int = 20
    out: str = str(RUNS_DIR / "sim_backends.mp4")


if __name__ == "__main__":
    args = tyro.cli(Args)
    frames = round(args.seconds * args.fps)
    rows = []
    for task in args.tasks:
        config, camera = TASKS[task]
        tiles = {renderer: [] for renderer in args.renderers}
        for physics in args.physics:
            video = {renderer: np.zeros((frames, 180, 240, 3), np.uint8) for renderer in args.renderers}
            try:
                start, steps = time.time(), 0
                views = {r: RenderConfig(camera, (240, 180), fovy=60, renderer=r) for r in args.renderers}
                env = Env(replace(config, num_envs=1, physics=physics, cameras=views))
                env.reset(seed=0)
                phase = torch.arange(env.action.shape[1], device=env.device)  # each action a sine of its own phase
                for k in range(frames):
                    while steps * env.dt < k / args.fps:  # the steps up to frame k's time
                        env.step(torch.cos(2 * math.pi * steps * env.dt + phase)[None])  # a 1 s period, full range
                        steps += 1
                    for renderer in args.renderers:
                        video[renderer][k] = env.cameras[renderer].render()[0].cpu().numpy()
                env.close()
                print(f"{task} on {physics}: {args.seconds} s simulated in {time.time() - start:.1f} s")
            except Exception as error:  # a backend that can't run the task: its tiles stay black
                print(f"{task} on {physics} failed: {error!r}")
            for renderer in args.renderers:
                for frame in video[renderer]:
                    cv2.putText(
                        frame, f"{task}: {physics}, {renderer}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,) * 3
                    )
                tiles[renderer].append(video[renderer])
        rows += [np.concatenate(tiles[renderer], axis=2) for renderer in args.renderers]  # backends side by side
    grid = np.concatenate(rows, axis=1)  # (frames, H x rows, W x backends, 3)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter.fourcc(*"mp4v"), args.fps, grid.shape[2:0:-1])
    for frame in grid:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"saved {args.out}")
