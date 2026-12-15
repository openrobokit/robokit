# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a torque-driven Unitree H1 jogs, ramping its forward speed to 2 m/s over 3 s, by velocity and gait costs."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.locomotion.h1_jog import DT, H1_JOG, STEPS, Targets, build_spec
from robokit.utils.visualize_utils import ViserMjcf


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(H1_JOG, rewards={}))  # it executes; the rollouts score

    # --- SimMPC: replan every step over a 0.5 s horizon of 6 nodes ---
    limits = env.sim.mjm.actuator_ctrlrange
    config = replace(presets.h1_jog, ctrl_std=(limits[:, 1] - limits[:, 0]) / 5)
    mpc = SimMPC(config, env, H1_JOG)
    print(f"planning {STEPS * DT:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, sensordata = time.perf_counter(), [], []
    obs, _ = env.reset()
    for t0 in range(STEPS):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
            sensordata.append(env.sim.data.torch.sensordata[0].clone())
        if t0 % 50 == 0:
            print(f"  t={t0 * DT:.0f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    qpos, data = torch.stack(qpos).cpu().numpy(), torch.stack(sensordata).cpu().numpy()

    # --- check: mean squared velocity error, with the yaw rate in degrees/s scaled by pi/180 ---
    names = ("torso_vel", "torso_gyro", "pelvis_zaxis", "torso_pos")
    vel, gyro, up, height = (env.sim.mjm.sensor(name).adr[0] for name in names)
    target = env.component(Targets).sensor_ref[:STEPS, vel : vel + 2]  # [speed, 0]
    error = np.sum((data[:, vel : vel + 2] - target) ** 2, 1)
    error = np.mean(error + (data[:, gyro + 2] * np.pi / 180) ** 2)
    fell = data[:, up + 2].min() < 0.3 or data[:, height + 2].min() < 0.5  # the pelvis past ~73 deg, the torso < 0.5 m
    passed = error < 0.025 and not fell
    print(f"jog: {'pass' if passed else 'FAIL'}, velocity tracking error {error:.4f} (m/s)^2, "
          f"{'fell' if fell else 'no fall'}, final speed {data[-50:, vel].mean():.2f} m/s, "
          f"travelled {qpos[-1, 0]:.1f} m")  # fmt: skip
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert passed, f"jog: velocity error {error:.3g} (m/s)^2, fell {fell}"

    # --- viewer: replay the simulated jog ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=12.0, height=2.0, position=(5.0, 0.0, 0.0))
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for q in qpos:
            viewer.update_qpos(q)
            time.sleep(DT)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
