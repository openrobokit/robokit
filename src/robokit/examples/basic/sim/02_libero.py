# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["robokit[mj,mjwarp,pt-cu126]", "opencv-python-headless"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""A LIBERO task, downloaded once: one CPU world steps and draws as LIBERO does, then many MuJoCo Warp worlds.

Usage:
    uv run src/robokit/examples/basic/sim/02_libero.py
    uv run src/robokit/examples/basic/sim/02_libero.py --task libero_object_swap-0 --worlds 512
"""

import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import tyro

from robokit.assets import RUNS_DIR
from robokit.assets.libero import fetch
from robokit.env import Env, Scene
from robokit.sim import MjWarpConfig
from robokit.tasks.benchmarks.libero import GOAL, Seeds


@dataclass
class Args:
    task: str = "libero_goal-0"
    """A LIBERO or LIBERO-Pro task on `openrobokit/benchmark`, `<suite>-<task>`."""
    steps: int = 100
    """Control steps (20 Hz) toward joint targets that wander about the start."""
    worlds: int = 2048
    """MuJoCo Warp's worlds, each from the next seed of the task's export."""
    out: str = str(RUNS_DIR / "libero.mp4")


if __name__ == "__main__":
    args = tyro.cli(Args)
    scene = Scene(str(fetch(args.task) / "scene.xml"), cpu_state=True)
    fast = {"physics": MjWarpConfig(legacy_boxes=True), "renderer": "mujoco", "cameras": {}, "render": None}
    runs = {"LIBERO's MuJoCo, 1 CPU world": {}, f"MuJoCo Warp, {args.worlds} worlds": {"num_envs": args.worlds, **fast}}
    frames, joints = [], []
    for name, changes in runs.items():
        env = Env(replace(GOAL, scene=scene, **changes))
        obs, _ = env.reset(seed=int(env.component(Seeds).resets["seed"][0]))
        rng, target = np.random.default_rng(0), obs["policy"].clone()
        start, drawing = time.time(), 0.0
        for step in range(args.steps):
            target[:, :7] += torch.as_tensor(rng.normal(0, 0.03, 7), dtype=target.dtype, device=target.device)
            target[:, 7:] = 0.04 * (step // 20 % 2)  # the gripper opens and closes each second
            obs, _, terminated, _, _ = env.step(target)
            if env.cameras:  # not timed: the steps' speed alone
                drawn = time.time()
                frames.append(env.cameras["agentview"].render()[0].cpu().numpy())
                drawing += time.time() - drawn
        if env.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - start - drawing
        joints.append(obs["policy"][0, :7].double().cpu())
        print(f"{name}: {args.steps * env.num_envs / seconds:.0f} steps/s, {int(terminated.sum())} worlds done")
        env.close()
    gap = float((joints[0] - joints[1]).abs().max())
    print(f"world 0's arm joints: {gap:.1e} rad from the CPU world's after {args.steps} steps")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter.fourcc(*"mp4v"), 20, frames[0].shape[1::-1])
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"saved {args.out}")
