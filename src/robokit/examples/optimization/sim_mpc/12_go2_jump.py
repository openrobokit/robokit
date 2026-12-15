# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a torque-driven Unitree Go2 makes four 40 cm jumps, landing each one's feet inside 10 cm target circles."""

import time
from dataclasses import replace

import numpy as np
import torch
import viser
import warp as wp

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.locomotion.go2_jump import FEET, GO2_JUMP, JUMPS, build_spec
from robokit.utils.visualize_utils import ViserMjcf


def main():
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(GO2_JUMP, rewards={}))  # it executes; the rollouts score

    # --- SimMPC: replan every step over a 0.4 s horizon of 6 nodes ---
    limits = env.sim.mjm.actuator_ctrlrange
    config = replace(presets.go2_jump, ctrl_std=0.9**4 * (limits[:, 1] - limits[:, 0]) / 2)
    mpc = SimMPC(config, env, GO2_JUMP)
    print(f"planning {JUMPS.steps * JUMPS.dt:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, sensordata = time.perf_counter(), [], []
    obs, _ = env.reset()
    for t0 in range(JUMPS.steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
            sensordata.append(env.sim.data.torch.sensordata[0].clone())
        if t0 % JUMPS.stage == 0:
            print(f"  t={t0 * JUMPS.dt:.0f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    qpos, data = torch.stack(qpos).cpu().numpy(), torch.stack(sensordata).cpu().numpy()

    # --- check: per landing, the worst step of its contact window (0.5-0.9 s into the stage); 0.4 is perfect ---
    adr = {name: env.sim.mjm.sensor(name).adr[0] for name in (*FEET, "torso_zaxis")}
    feet = np.stack([data[:, adr[f] : adr[f] + 3] for f in FEET], 1)
    k, stage = np.arange(len(feet)), JUMPS.stages[: len(feet)]
    inside = np.sum((feet[:, None, :, :2] - JUMPS.circles[None, :, :, :2]) ** 2, -1) <= 0.1**2  # (step, stage, foot)
    down, now = feet[..., 2] <= JUMPS.foot_radius + 0.001, inside[k, stage]
    before = inside[k, stage - 1] & (stage > 0)[:, None]
    # a step scores 0.1 per foot down in its circle, minus 0.1 per foot down elsewhere (the previous circle excepted)
    reward = 0.1 * np.sum(down & now, 1) - 0.1 * (np.sum(down & ~now, 1) - np.sum(down & before, 1))
    since = k % JUMPS.stage
    window = (since >= JUMPS.stage // 2) & ((since < JUMPS.stage * 9 // 10) | (stage == 4))
    score = np.mean([reward[window & (stage == j)].min() / 0.4 for j in range(1, 5)])
    upright = data[:, adr["torso_zaxis"] + 2].min()
    passed = score >= 0.99 and upright > 0.3
    print(f"jumps: {'pass' if passed else 'FAIL'}, landing score {score:.2f} of 1, torso tilt at most "
          f"{np.degrees(np.arccos(upright)):.0f} deg, travelled {qpos[-1, 0]:.2f} m")  # fmt: skip
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert passed, f"jumps: landing score {score:.3g}, torso up {upright:.3g}"

    # --- viewer: replay the simulated jumps over the target circles ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=3.0, height=1.0, position=(0.8, 0.0, 0.0))
    for i, (x, y, _) in enumerate(JUMPS.circles.reshape(-1, 3)):
        server.scene.add_icosphere(f"/circles/{i}", radius=0.02, color=(255, 120, 0), position=(x, y, 0.0))
    viewer = ViserMjcf(server, build_spec().to_xml())
    while True:
        for q in qpos:
            viewer.update_qpos(q)
            time.sleep(JUMPS.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    main()
