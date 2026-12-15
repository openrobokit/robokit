# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: repair a noisy MimicGen Square demonstration, in which a Panda fits a square nut onto its peg."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit import mdp
from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.sim import build_sim
from robokit.tasks.gripper.demo_repair import DEMO_REPAIR, DT, Demo
from robokit.utils.visualize_utils import ViserMjcf


MPC = presets.demo_repair


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(DEMO_REPAIR, rewards={}))  # it holds the state each plan starts from
    demo = env.component(Demo).demo
    mpc, steps, nut = SimMPC(MPC, env, DEMO_REPAIR), len(demo["ctrl_ref"]), demo["nut"]
    model, ctrl_ref, bounds = demo["model"], demo["ctrl_ref"], env.component(mdp.ReferenceTarget).bounds.cpu().numpy()
    print(f"repairing {steps * DT:.1f} s of a Square D0 Panda demo")

    # --- open-loop: the observed commands in MuJoCo, and then SimMPC's offsets from them, planned on MuJoCo Warp ---
    open_loop, repaired, world = [], [], build_sim(model, "mujoco", 1, cpu_state=True, data=demo["state"])
    for ctrl in ctrl_ref:
        world.data.ctrl.assign(ctrl[None])
        world.step()
        open_loop.append(world.data.qpos.numpy()[0].copy())
    print("planning (the first plan compiles kernels) ...")
    begin, world = time.perf_counter(), build_sim(model, "mujoco", 1, cpu_state=True, data=demo["state"])
    for t0 in range(0, steps, MPC.ctrl_steps):
        state = world.state()
        cpu = {f"sim/{k}": torch.as_tensor(state[k])[None] for k in ("qpos", "qvel", "qacc_warmstart", "time")}
        env.set_state({**cpu, "steps": torch.tensor([t0])})  # MuJoCo's state
        offsets = mpc.get_action().cpu().numpy()[:, 0]
        for k, offset in enumerate(offsets):
            world.data.ctrl.assign(np.clip(ctrl_ref[min(t0 + k, steps - 1)] + offset, *bounds.T)[None])
            world.step()
            repaired.append(world.data.qpos.numpy()[0].copy())
        print(f"  t={t0 * DT:.2f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    open_loop, repaired = np.array(open_loop), np.array(repaired[:steps])
    for name, qpos in [("open-loop", open_loop), ("SimMPC", repaired)]:
        error = np.linalg.norm(qpos[-1, nut : nut + 3] - demo["qpos_ref"][-1, nut : nut + 3])
        print(f"{name}: nut ends {100 * error:.1f} cm from the demo's, {'pass' if error < 0.02 else 'fail'} (< 2 cm)")
    print(f"planned in {time.perf_counter() - begin:.0f} s")
    assert error < 0.02, f"SimMPC's nut ends {100 * error:.3g} cm from the demo's"

    # --- viewer: replay the repaired motion, the open-loop replay or the recorded demo ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=2.0, height=2.0)
    shown = server.gui.add_dropdown("Replay", ("SimMPC", "open-loop", "recorded demo"))
    viewer = ViserMjcf(server, demo["xml"])
    replays = {"SimMPC": repaired, "open-loop": open_loop, "recorded demo": demo["qpos_ref"][1:]}
    while True:
        for k in range(0, steps, 10):
            viewer.update_qpos(replays[shown.value][k])
            time.sleep(10 * DT)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
