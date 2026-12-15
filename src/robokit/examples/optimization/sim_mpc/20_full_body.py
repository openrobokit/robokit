# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a G1 with Inspire hands tracks a retargeted interaction (body, hands, objects) of ParaHome, GRAB, HIMO, ...

Usage:
    uv run 20_full_body.py --dataset grab --clip s1_apple_eat_1/000030_000296
"""

import argparse
import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.assets import RUNS_DIR
from robokit.env import Build, Env
from robokit.helpers.full_body_retargeting import (
    DATASETS,
    FullBodyRetargeter,
    find_intervals,
    load_clip,
    sequences,
    solve_grasp_refine,
)
from robokit.helpers.full_body_retargeting.physics import DT, physics_scene
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.dex.hoi_tracking import HOI_TRACKING, build_scene
from robokit.utils.visualize_utils import ViserMjcf


MPC = presets.full_body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="parahome", choices=DATASETS)
    parser.add_argument("--clip", help="SEQUENCE/START_END in 30 fps frames, as 09 saves it (default: the first)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-viz", action="store_true", help="save the rollout and exit")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # --- clip: the interaction, retargeted with its held grasps ---
    sequence, span = args.clip.split("/") if args.clip else (sequences(args.dataset)[0], "")
    intervals = find_intervals(args.dataset, sequence, device)
    interval = next(i for i in intervals if not span or f"{i.start:06d}_{i.end:06d}" == span)
    clip = load_clip(interval, device=device, load_scene=True)
    print(
        f"{args.dataset} {sequence}/{interval.start:06d}_{interval.end:06d}: {interval.label} ({clip.num_frames} frames)"
    )
    qpos = solve_grasp_refine(clip, FullBodyRetargeter(device=device, load_meshes=True)).qpos

    # --- physics: SimMPC tracks the retarget, the body's noise 0.05 rad, the fingers' 0.1 ---
    spec, reference = physics_scene(clip, qpos)
    scene = Build(build_scene, scenes=[spec], references=[reference], nconmax=128)
    config = replace(HOI_TRACKING, num_envs=1, scene=scene)
    env = Env(replace(config, rewards={}))  # it executes; the rollouts score
    model = env.sim.mjm
    finger = np.array([model.joint(model.actuator_trnid[a, 0]).name[:2] in ("L_", "R_") for a in range(model.nu)])
    mpc = SimMPC(replace(MPC, ctrl_std=np.where(finger, 0.1, MPC.ctrl_std), seed=args.seed), env, config)
    start, out = time.perf_counter(), []
    obs, _ = env.reset()
    out.append(env.sim.data.torch.qpos[0].clone())
    for _ in range(0, reference["steps"], MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            obs, *_ = env.step(action)
            out.append(env.sim.data.torch.qpos[0].clone())
    sim = torch.stack(out).cpu().numpy().astype(np.float64)[: reference["steps"] + 1]
    ref = reference["qpos"][: len(sim)]

    # --- check: pelvis and object errors; a fall: the pelvis 25 cm low, or tilted 60 degrees from the reference ---
    objects = [model.jnt_qposadr[model.joint(f"object_{k}").id] for k in range(len(clip.object_names))]
    pelvis = np.linalg.norm(sim[:, :3] - ref[:, :3], axis=1).mean()
    error = np.mean([np.linalg.norm(sim[:, a : a + 3] - ref[:, a : a + 3], axis=1) for a in objects], axis=0)
    up = [np.c_[w * y + x * z, y * z - w * x, 0.5 - x * x - y * y] * 2 for w, x, y, z in (sim[:, 3:7].T, ref[:, 3:7].T)]
    fell = np.flatnonzero((sim[:, 2] < ref[:, 2] - 0.25) | ((up[0] * up[1]).sum(1) < 0.5))
    fell_s = float(fell[0] * DT) if len(fell) else None
    held = error.mean() < 0.1 and fell_s is None
    print(
        f"pelvis error {100 * pelvis:.1f} cm, object error {100 * error.mean():.1f} cm mean, "
        f"{'fell at ' + format(fell_s, '.1f') + ' s' if fell_s is not None else 'upright'}: "
        f"{'held' if held else 'dropped'}; planned {time.perf_counter() - start:.0f} s for {len(sim) * DT:.1f} s"
    )
    output = RUNS_DIR / "full_body_mpc" / args.dataset / f"{sequence}_{interval.start:06d}_{interval.end:06d}"
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / f"seed{args.seed}.npz", qpos=sim, reference=ref, objects=objects, text=interval.text,
             object_names=clip.object_names, pelvis_cm=100 * pelvis, object_cm=100 * error.mean(),
             fell_s=np.nan if fell_s is None else fell_s, seconds=time.perf_counter() - start)  # fmt: skip
    (output / "scene.xml").write_text(spec.to_xml())  # (replayable alone)
    print(f"saved {output / f'seed{args.seed}.npz'}")
    if args.no_viz:
        return

    # --- viewer: replay the simulated motion, or the kinematic reference it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=6.0, height=6.0, position=(*ref[0, :2], float(spec.geom("floor").pos[2])))
    show_reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewer = ViserMjcf(server, spec.to_xml())
    while True:
        for k in range(len(sim)):
            viewer.update_qpos(ref[k] if show_reference.value else sim[k])
            time.sleep(DT)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
