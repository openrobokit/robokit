# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a Franka FR3 tilts a plate on its flange to roll a ball after a drifting goal point on the plate."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.sim import build_sim
from robokit.tasks.gripper.fr3_balance import FR3_BALANCE, GOAL, REST, build_spec
from robokit.utils.visualize_utils import ViserMjcf


STEPS, PASS = 1000, 0.0061  # 10 s at 100 Hz; the accumulated squared error a 2,800-sample MPPI reaches in 10 s
MPC = presets.fr3_balance


def main():
    """Balance the ball with MPPI."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(FR3_BALANCE, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, FR3_BALANCE)
    print(f"planning {STEPS / 100:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, sensordata = time.perf_counter(), [], []
    obs, _ = env.reset()
    for t0 in range(0, STEPS, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
            sensordata.append(env.sim.data.torch.sensordata[0].clone())
        if t0 % 200 == 0:
            print(f"  t={t0 / 100:.0f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.2f}")
    qpos, sensordata = torch.stack(qpos).cpu().numpy(), torch.stack(sensordata).cpu().numpy()
    planned = time.perf_counter() - start

    # --- check: the ball never drops 16 cm below the plate; its squared distance to the goal, every 0.05 s x 0.05 s ---
    ball_on_plate, goal = sensordata[::5], GOAL[:STEPS:5]
    error = 0.05 * np.sum((ball_on_plate - goal) ** 2)
    fell = bool(np.any(ball_on_plate[:, 2] < REST - 0.16))
    distance = np.linalg.norm(ball_on_plate[:, :2] - goal[:, :2], axis=1)
    ok = error <= PASS and not fell
    print(
        f"balance: {'pass' if ok else 'fail'}, {'fell' if fell else 'kept the ball'}, "
        f"accumulated squared error {error:.4f} (pass <= {PASS}), {100 * distance.mean():.1f} cm from the goal on average"
    )
    print(f"planned in {planned:.0f} s")
    assert ok, f"balance: accumulated squared error {error:.3g}, fell {fell}"

    # --- viewer: replay the simulated motion with the goal as a green ghost on the plate ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=1.0, height=1.0, position=(0.3, 0.0, 0.0))
    viewer = ViserMjcf(server, build_spec().to_xml())
    ghost = server.scene.add_icosphere("/goal", radius=0.04, color=(40, 200, 40), opacity=0.3)
    kin, plate = build_sim(env.sim.mjm, "mujoco", 1, cpu_state=True), env.sim.mjm.body("plate").id
    while True:
        for k in range(0, STEPS, 2):
            viewer.update_qpos(qpos[k])
            kin.data.qpos.assign(qpos[k][None])
            kin.kinematics()
            ghost.position = kin.data.xpos.numpy()[0, plate] + kin.data.xmat.numpy()[0, plate] @ GOAL[k]
            time.sleep(2 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
