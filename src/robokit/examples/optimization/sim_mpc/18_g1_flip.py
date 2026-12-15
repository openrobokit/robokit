# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""iLQR MPC: a Unitree G1 backflips with SimMPC's costs, tracking a mocap flip."""

import copy
import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit import mdp
from robokit.env import Env
from robokit.helpers.sim_mpc import presets
from robokit.opt.ilqr_optimizer import ILQROptimizer
from robokit.opt.var_values import VectorVar
from robokit.sim import SimDynamics, build_sim
from robokit.tasks.locomotion.g1_flip import BODIES, G1_FLIP, TRACK, Reference, build_spec
from robokit.utils.visualize_utils import ViserMjcf


HORIZON, PERIOD = 50, 10  # frames planned ahead, frames executed a plan
PASS = 0.03  # mean body position error (m) relative to the pelvis


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(G1_FLIP, rewards={}))  # it executes; iLQR scores the terms
    clip = env.component(Reference).clip

    # --- iLQR MPC on torques held a frame, 50 frames ahead, replanned every 10 frames, 20 iterations ---
    terms = [copy.copy(env.component(mdp.CostReward, k).template) for k in G1_FLIP.rewards]  # its own, to resolve
    ilqr = ILQROptimizer(SimDynamics(env.sim, TRACK.sub), terms, presets.g1_flip)
    state = [wp.zeros_like(x) for x in (env.sim.data.qpos, env.sim.data.qvel)]
    start = ilqr.dynamics.build_state(*state)
    torque = clip["torque"]
    plan = VectorVar(wp.array(torque[:HORIZON].reshape(1, -1), dtype=float))  # the clip's torques, then the last plan's
    print(f"planning {TRACK.frames / 50:.0f} s of motion (the first plan compiles kernels) ...")
    start_time, qpos = time.perf_counter(), []
    for frame in range(0, TRACK.frames, PERIOD):
        for out, x in zip(state, (env.sim.data.qpos, env.sim.data.qvel)):
            wp.copy(out, x)
        ilqr.set_start(start, frame * TRACK.sub)
        _, cost = ilqr.solve(plan)
        u = plan.x.numpy().reshape(HORIZON, -1)
        for k in range(PERIOD * TRACK.sub):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            env.step(u[k // TRACK.sub][None])
        tail = torque[np.minimum(frame + HORIZON + np.arange(PERIOD), TRACK.frames)]  # the clip's, past the plan's end
        plan.x.assign(np.r_[u[PERIOD:], tail].reshape(1, -1))
        if frame % 25 == 0:
            print(f"  t={frame / 50:.1f} s: cost {cost.numpy()[0] / (HORIZON * TRACK.sub):.2f}")
    planned, qpos = time.perf_counter() - start_time, torch.stack(qpos).cpu().numpy()

    # --- check: body positions relative to the pelvis match the clip's, and the torso ends upright ---
    model = env.sim.mjm
    ids, xpos, kin = [model.body(b).id for b in BODIES], [], build_sim(model, "mujoco", 1, cpu_state=True)
    for q in qpos[:: TRACK.sub]:
        kin.data.qpos.assign(q[None])
        kin.kinematics()
        xpos.append(kin.data.xpos.numpy()[0, ids])
    xpos, target = np.array(xpos), clip["body_pos_w"][: TRACK.frames, np.array(ids) - 1] + [0, 0, TRACK.lift]
    error = np.linalg.norm((xpos - xpos[:, :1]) - (target - target[:, :1]), axis=2).mean()
    upright = kin.data.xmat.numpy()[0, model.body("torso_link").id, 2, 2]  # z of the torso's up axis at the last frame
    ok = error <= PASS and upright >= 0.9
    print(
        f"flip: {'pass' if ok else 'FAIL'}, body error {100 * error:.1f} cm "
        f"(pass <= {100 * PASS:.0f}), torso up {upright:.2f} at the end (pass >= 0.9)"
    )
    print(f"planned in {planned:.0f} s")
    assert ok, f"flip: body error {100 * error:.3g} cm, torso up {upright:.3g}"

    # --- viewer: replay the simulated motion, or the clip it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=4.0, height=4.0)
    reference = server.gui.add_checkbox("Show the clip", False)
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for k in range(0, TRACK.frames * TRACK.sub, TRACK.sub):
            viewer.update_qpos(clip["qpos"][k // TRACK.sub] if reference.value else qpos[k])
            time.sleep(TRACK.sub * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
