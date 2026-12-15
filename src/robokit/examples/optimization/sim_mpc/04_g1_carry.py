# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a Unitree G1 carries a box 1.4 m, tracking a human OMOMO clip that robokit retargets with its contacts."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.locomotion.g1_carry import G1_CARRY, Reference, build_spec
from robokit.utils.visualize_utils import ViserMjcf


MPC = presets.g1_carry


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    print("retargeting the OMOMO clip ...")
    env = Env(replace(G1_CARRY, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, G1_CARRY)
    qpos_ref = env.component(Reference).qpos_ref
    n = len(qpos_ref)
    steps = (n - 1) // MPC.ctrl_steps * MPC.ctrl_steps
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

    # --- check: pelvis error, no fall, the box lifted and set down within 10 cm of its goal ---
    pelvis = np.linalg.norm(sim[:, :3] - ref[:, :3], axis=1).mean()
    box_error = np.linalg.norm(sim[:, 36:39] - ref[:, 36:39], axis=1).mean()
    goal = np.linalg.norm(sim[-1, 36:39] - qpos_ref[n - 1, 36:39])
    lowest, lift = sim[:, 2].min(), sim[:, 38].max() - sim[0, 38]
    ok = pelvis <= 0.1 and lowest >= ref[:, 2].min() - 0.1 and goal <= 0.1
    print(
        f"G1: pelvis error {100 * pelvis:.1f} cm mean, lowest pelvis {lowest:.2f} m; box error {100 * box_error:.1f} cm "
        f"mean, lifted {100 * lift:.0f} cm, {100 * goal:.1f} cm from its goal: {'pass' if ok else 'FAIL'}"
    )
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert ok, f"carry: pelvis {100 * pelvis:.3g} cm, lowest {lowest:.3g} m, box {100 * goal:.3g} cm from its goal"

    # --- viewer: replay the simulated motion, or the kinematic reference it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=4.0, height=4.0, position=(*qpos_ref[0, :2], 0.0))
    reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for k in range(steps):
            viewer.update_qpos(qpos_ref[k] if reference.value else sim[k])
            time.sleep(env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
