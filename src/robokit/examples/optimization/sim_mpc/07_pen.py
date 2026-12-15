# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a palm-up hand (a Sharpa Wave by default) spins a 14 cm pen about the palm normal, with no training.

Usage:
    uv run src/robokit/examples/optimization/sim_mpc/07_pen.py --hand leap
"""

import time
from dataclasses import replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.env import Build, Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.dex.pen import PEN, SPIN, Costs, build_scene, build_spec
from robokit.utils.visualize_utils import ViserMjcf


def main(hand: str = "sharpa"):
    """Spin the pen with `hand` (`robokit.assets.robots.end_effectors.NAMES`), print its turns, replay the motion."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    task = replace(PEN, scene=Build(build_scene, hand=hand))
    env = Env(replace(task, rewards={}))  # it executes; the rollouts score
    mjm = env.sim.mjm
    pen = mjm.jnt_qposadr[mjm.body_jntadr[mjm.body("pen").id]]  # its free joint's position, then orientation
    # the weak distal joints need twice the noise to move a fingertip
    config = replace(presets.pen, ctrl_std=np.where(mjm.actuator_gainprm[:, 0] < 2, 0.24, 0.12))
    mpc = SimMPC(config, env, task)

    # the heading runs on a clock, up to `SPIN.lead` ahead of the pen, `SPIN.turns` in all
    costs, axis = env.component(Costs), mjm.sensor("axis").adr[0]
    print(f"planning {SPIN.steps * env.dt:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, sensordata = time.perf_counter(), [], []
    obs, _ = env.reset()
    for clock in range(0, SPIN.steps, config.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
            sensordata.append(env.sim.data.torch.sensordata[0].clone())
        costs.lead(clock + config.ctrl_steps)
    planned = time.perf_counter() - start
    qpos, sensordata = torch.stack(qpos).cpu().numpy(), torch.stack(sensordata).cpu().numpy()
    turns = np.unwrap(np.arctan2(sensordata[:, axis + 1], sensordata[:, axis]))
    dropped = bool(np.any(qpos[:, pen + 2] < qpos[0, pen + 2] - 0.03))
    spun = (turns[-1] - turns[0]) / (2 * np.pi)
    print(f"pen: {spun:.2f} turns in {SPIN.steps * env.dt:.0f} s, {'dropped' if dropped else 'never dropped'}")
    print(f"planned in {planned:.0f} s")
    # the task holds its results on its original hand; another only has to run (dex_hands.csv)
    assert spun >= 0.1 or hand != "sharpa", f"the pen turned {spun:.3g} times"

    # --- viewer: replay the simulated motion ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    viewer = ViserMjcf(server, build_spec(hand).to_xml())
    while True:
        for k in range(0, SPIN.steps, 4):
            viewer.update_qpos(qpos[k])
            time.sleep(4 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
