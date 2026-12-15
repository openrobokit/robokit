# /// script
# requires-python = ">=3.10"
# dependencies = [  # the offline benchmark's stack (run_benchmark.py), so both print the same numbers
#   "robokit[mjwarp,pt-cu126]",
#   "mujoco==3.17.0",
#   "mujoco-warp==3.17.0",
#   "warp-lang==1.18.0",
# ]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""A hand's SPIDER clips, each in its own scene, tracked at once by batched SimMPC; the offline benchmark's metrics."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import mujoco
import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.assets.datasets import spider
from robokit.env import Build, Env
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.dex.hoi_tracking import HOI_TRACKING, HOI_TRACKING_FAST, build_scene
from robokit.utils.visualize_utils import ViserMjcf


def main(hand: str = "sharpa", clips: int = 50, fast: bool = False):
    """Track SPIDER's kinematic retarget of the offline benchmark's draw, print its metrics, then replay the best.

    Args:
        hand: allegro, inspire, sharpa or xhand.
        clips: How many a dataset, the benchmark's fixed draw (50: all 200 of `run_benchmark.py physics`).
        fast: `presets.hand_retargeting_fast`, its rollouts on `HOI_TRACKING_FAST` (`run_benchmark.py physics_fast`).
    """
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    mpc = presets.hand_retargeting_fast if fast else presets.hand_retargeting
    start = time.time()  # as the benchmark times it: the clips, then one instance a clip
    names = spider.clip_names(hand, clips)
    with ThreadPoolExecutor(32) as pool:  # each clip's scene and SPIDER's kinematic retarget, longest first
        loaded = sorted(pool.map(spider.load_clip, names, [hand] * len(names)), key=lambda c: -c["steps"])
    states, seconds, size = [], 0.0, 22400 // mpc.num_samples  # clips a batch: 50 x 448 draws fill a 24 GB card
    for b in range(0, len(loaded), size):  # batches, each as long as its longest clip
        env = planner = None  # the last batch's worlds freed first: two don't fit a 24 GB card
        c = loaded[b : b + size]  # each SPIDER's scene and kinematic retarget: its `qpos`, `qvel` `dt` apart
        scene = Build(build_scene, scenes=[x["scene"] for x in c], references=c, nconmax=64)
        task = replace(HOI_TRACKING, num_envs=len(c), scene=scene)
        env = Env(replace(task, rewards={}))  # it executes; the rollouts score
        planner = SimMPC(mpc, env, replace(task, physics=HOI_TRACKING_FAST.physics) if fast else task)
        tic = time.perf_counter()
        obs, _ = env.reset()
        qpos = [env.sim.data.torch.qpos.clone()]  # row k: the state after k steps
        for _ in range(0, max(x["steps"] for x in c), mpc.ctrl_steps):
            for action in planner.get_action(obs):
                obs, *_ = env.step(action)
                qpos.append(env.sim.data.torch.qpos.clone())
        seconds += time.perf_counter() - tic
        q = torch.stack(qpos, 1).cpu().numpy().astype(np.float64)
        states += [q[i, : clip["steps"] + 1] for i, clip in enumerate(c)]
    elapsed = time.time() - start
    with ThreadPoolExecutor(16) as pool:  # each clip's metrics at the reference's 12.5 Hz, its scene compiled at once
        rows = list(pool.map(lambda c, q: HandRetargeterOffline.compute_metrics(
            mujoco.MjModel.from_xml_path(str(c["scene"])), q[1::8], 0.08, reference=c["qpos"]
        ) | dict(zip(("dataset", "clip"), c["clip"].split("/"))), loaded, states))  # fmt: skip
    median = lambda k: float(np.median([r[k] for r in rows]))
    print(f"{hand}: {len(rows)} clips, success {100 * np.mean([r['success'] for r in rows]):.1f}%, object "
          f"{100 * median('obj_pos_err'):.2f} cm and {np.degrees(median('obj_quat_err')):.1f} deg (medians), ADD-AUC10 "
          f"{100 * np.mean([r['add_auc10'] for r in rows]):.1f}, {sum(r['frames'] for r in rows) / elapsed:.0f} reference "
          f"frames a second ({elapsed:.0f} s in all; SimMPC {seconds:.0f} s)")  # fmt: skip
    print("smoothness (medians, at the reference's 12.5 Hz): "
          + ", ".join(f"{k} {median(k):.3g}" for k in HandRetargeterOffline.METRICS))  # fmt: skip

    # --- viewer: each dataset's best-tracked clip, side by side, at the reference's 12.5 Hz ---
    datasets = sorted({r["dataset"] for r in rows})
    best = [
        min((k for k, r in enumerate(rows) if r["dataset"] == d), key=lambda k: rows[k]["obj_pos_err"])
        for d in datasets
    ]
    server = viser.ViserServer()
    show_reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewers, shown = [], []
    for b, k in enumerate(best):
        server.scene.add_frame(f"/clip{b}", position=(0.0, 0.5 * b, 0.0), show_axes=False)
        viewers.append(ViserMjcf(server, str(loaded[k]["scene"]), root_node_name=f"/clip{b}"))
        shown.append((loaded[k]["qpos"], states[k][1::8]))
    print("replaying " + ", ".join(f"{rows[k]['dataset']}/{rows[k]['clip']}" for k in best) + "; Ctrl+C to stop")
    while True:
        for f in range(max(len(ref) for ref, _ in shown)):
            for viewer, (ref, q) in zip(viewers, shown):
                viewer.update_qpos(ref[min(f, len(ref) - 1)] if show_reference.value else q[min(f, len(q) - 1)])
            time.sleep(0.08)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
