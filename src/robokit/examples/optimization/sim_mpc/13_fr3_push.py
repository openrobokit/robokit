# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
# pyright: reportArgumentType=false
"""SimMPC: a Franka FR3 with a pusher stick pushes a T block on a table to a goal 15 cm away, turned 45 degrees."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.gripper.fr3_push import BARS, FR3_PUSH, GOAL, Costs, build_spec
from robokit.utils.visualize_utils import ViserMjcf
from robokit.xform.numpy import quaternion_apply, quaternion_invert, quaternion_multiply


STEPS = 1000  # 10 s at 100 Hz
MPC = presets.fr3_push


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(FR3_PUSH, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, FR3_PUSH)
    print(f"planning {STEPS / 100:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, STEPS, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        if t0 % 200 == 0:
            print(f"  t={t0 / 100:.0f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.1f}")
    qpos = torch.stack(qpos).cpu().numpy()
    planned = time.perf_counter() - start

    # --- check: over the last 1 s the block's center stays within 2 cm of the goal's, its angle within 0.2 rad ---
    q, block = qpos[-100:, 7:], env.sim.mjm.body("block").ipos
    position = np.linalg.norm(q[:, :3] + quaternion_apply(q[:, 3:], block) - env.component(Costs).goal_com, axis=1)
    turn = quaternion_multiply(quaternion_invert(np.asarray(GOAL[3:])), q[:, 3:])
    angle = 2 * np.arctan2(np.linalg.norm(turn[:, 1:], axis=1), np.abs(turn[:, 0]))
    ok = position.max() <= 0.02 and angle.max() <= 0.2
    print(
        f"push: {'pass' if ok else 'fail'}, last 1 s at most "
        f"{100 * position.max():.1f} cm and {angle.max():.2f} rad off the goal (pass <= 2 cm, 0.2 rad)"
    )
    print(f"planned in {planned:.0f} s")
    assert ok, f"block off the goal: {100 * position.max():.3g} cm, {angle.max():.3g} rad"

    # --- viewer: replay the simulated push with the goal pose as a green ghost ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=1.0, height=1.0, position=(0.5, 0.0, -0.01))
    viewer = ViserMjcf(server, build_spec().to_xml())
    server.scene.add_frame("/goal", show_axes=False, position=GOAL[:3], wxyz=GOAL[3:])
    for size, x, _ in BARS:
        server.scene.add_box(f"/goal/{x}", (40, 200, 40), 2 * np.asarray(size), opacity=0.3, position=(x, 0, 0))
    while True:
        for k in range(0, STEPS, 2):
            viewer.update_qpos(qpos[k])
            time.sleep(2 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
