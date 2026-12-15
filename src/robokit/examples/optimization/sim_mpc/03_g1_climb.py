# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a Unitree G1 climbs a 0.7 m box on hands and knees, tracking human mocap that robokit retargets."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.locomotion.g1_climb import G1_CLIMB, Reference, build_spec
from robokit.utils.visualize_utils import ViserMjcf


MPC = presets.g1_climb


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    print("retargeting the mocap clip (about 100 s) ...")
    env = Env(replace(G1_CLIMB, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, G1_CLIMB)
    qpos_ref = env.component(Reference).qpos_ref
    steps = (len(qpos_ref) - 1) // MPC.ctrl_steps * MPC.ctrl_steps
    print(f"planning {steps / 50:.1f} s of motion (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        if t0 % 50 == 0:
            print(f"  t={t0 / 50:.1f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    sim, ref = torch.stack(qpos).cpu().numpy(), qpos_ref[:steps]

    # --- check: pelvis and joint errors; no fall; standing on the box at the end ---
    position = np.linalg.norm(sim[:, :3] - ref[:, :3], axis=1).mean()
    rotation = 2 * np.arccos(np.clip(np.abs(np.sum(sim[:, 3:7] * ref[:, 3:7], 1)), 0, 1)).mean()
    joints = np.linalg.norm(sim[:, 7:] - ref[:, 7:], axis=1).mean()
    lowest, final = sim[:, 2].min(), sim[-1, 2]
    ok = position <= 0.1 and rotation <= 0.5 and lowest >= 0.5 and final >= ref[-1, 2] - 0.1
    print(
        f"G1: pelvis error {100 * position:.1f} cm, {rotation:.2f} rad mean; joint error {joints:.2f} rad mean; "
        f"lowest pelvis {lowest:.2f} m, final {final:.2f} m: {'pass' if ok else 'FAIL'}"
    )
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert ok, f"climb: pelvis {100 * position:.3g} cm, {rotation:.3g} rad off, lowest/final {lowest:.3g}/{final:.3g} m"

    # --- viewer: replay the simulated motion, or the kinematic reference it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=6.0, height=6.0)
    reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for k in range(steps):
            viewer.update_qpos(qpos_ref[k] if reference.value else sim[k])
            time.sleep(env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
