# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a Unitree G1 sprints in physics, tracking an AMASS clip retargeted kinematically to the G1."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.locomotion.g1_amass import G1_AMASS, Reference, build_spec
from robokit.utils.visualize_utils import ViserMjcf


MPC = presets.g1_amass


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(G1_AMASS, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, G1_AMASS)
    clip = env.component(Reference).clip
    qpos_ref, n = clip["qpos_ref"], len(clip["qpos"])
    steps = -(-len(qpos_ref) // MPC.ctrl_steps) * MPC.ctrl_steps
    print(f"planning {steps / 60:.1f} s of motion (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        if t0 % 30 == 0:
            print(f"  t={t0 / 60:.1f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    qpos = torch.stack(qpos).cpu().numpy()

    # --- check: pelvis and joint errors at the clip's frames (each frame two sim steps); no fall ---
    sim = qpos[1::2][:n]
    ref = clip["qpos"][: len(sim)]
    position = np.linalg.norm(sim[:, :3] - ref[:, :3], axis=1).mean()
    rotation = 2 * np.arccos(np.clip(np.abs(np.sum(sim[:, 3:7] * ref[:, 3:7], 1)), 0, 1)).mean()
    joints = np.linalg.norm(sim[:, 7:] - ref[:, 7:], axis=1).mean()
    lowest = qpos[:, 2].min()
    ok = position <= 0.1 and rotation <= 0.5 and lowest >= 0.4
    print(
        f"G1: pelvis error {100 * position:.1f} cm, {rotation:.2f} rad mean; joint error {joints:.2f} rad mean; "
        f"lowest pelvis {lowest:.2f} m: {'pass' if ok else 'FAIL'}"
    )
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert ok, f"sprint: pelvis {100 * position:.3g} cm, {rotation:.3g} rad, lowest {lowest:.3g} m"

    # --- viewer: replay the simulated motion, or the kinematic reference it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=6.0, height=6.0, position=(*qpos_ref[n, :2], 0.0))
    reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for k in range(steps):
            viewer.update_qpos(qpos_ref[min(k, len(qpos_ref) - 1)] if reference.value else qpos[k])
            time.sleep(env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
