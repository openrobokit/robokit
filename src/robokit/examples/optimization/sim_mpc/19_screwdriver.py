# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a palm-down hand twirls a free precision screwdriver to drive a slotted screw two turns."""

import time
from dataclasses import replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.env import Build, Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.tasks.dex.screwdriver import (
    GRIP,
    SCREWDRIVER,
    SCREWDRIVER_PLAN,
    TWIRL,
    Costs,
    build_scene,
    build_spec,
)
from robokit.utils.visualize_utils import ViserMjcf


STEPS = 1500  # 15 s at the 10 ms step


class Lead:
    """Before each plan: the screw's goal, the tips' heights and their grip timing over the next `horizon` steps."""

    def __init__(self, env: Env, horizon: int):
        model = env.sim.mjm
        self.horizon, self.clock, self.twirl, self.holding = horizon, 0, 0.0, False
        self.turn, self.tool = model.joint("turn").qposadr[0], model.joint("tool").qposadr[0]
        self.first = np.float64(env.sim.data.qpos.numpy()[0, self.turn])  # the start's angle
        self.height = env.component(Costs).heights
        self.ref = env.component(Costs).sensor_ref.numpy()

    def __call__(self, env: Env):
        model, horizon, dt = env.sim.mjm, self.horizon, env.dt
        q, clock = env.sim.data.qpos.numpy()[0], int(env.steps[0])
        angle, elapsed, self.clock = q[self.turn] - self.first, clock - self.clock, clock
        x, y = q[self.tool + 4], q[self.tool + 5]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x**2 + y**2), -1, 1)))
        # then all three hold and the screw keeps its angle
        self.holding = tilt > TWIRL.hold - 1 if self.holding else tilt > TWIRL.hold
        self.twirl += 0.0 if self.holding else elapsed * dt  # the twirl's clock, stopped while holding
        t = self.twirl + np.arange(horizon + 1) * dt
        goal = min(np.floor(angle / TWIRL.quarter) + 2, np.floor(self.twirl / TWIRL.pace) + 2, TWIRL.goals)
        window, ref = slice(clock, clock + horizon + 1), self.ref[0]
        ref[window, model.sensor("turn").adr[0]] = self.first + (angle if self.holding else goal * TWIRL.quarter)
        tips = [model.sensor(f).adr[0] + 2 for f in GRIP.tips]  # sinking 0.8 mm a turn
        ref[window, tips] = self.height - angle * 0.0008 / (2 * np.pi) - TWIRL.press
        env.component(Costs).sensor_ref.assign(self.ref)
        grip = np.zeros((1, TWIRL.steps, 3))
        grip[0, window] = self.holding | (
            (t[:, None] / TWIRL.period + [0.0, 0.0, 0.5]) % 1 < [TWIRL.duty, 2.0, TWIRL.duty]
        )
        env.component(Costs).grip.assign(grip)


def main(hand: str = "sharpa"):
    """Drive the screw with `hand` (`end_effectors.NAMES`), then replay the motion."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    # executes the plans; their rollouts run on the planning model
    env = Env(replace(SCREWDRIVER, rewards={}, scene=Build(build_scene, hand=hand)))
    plan = replace(SCREWDRIVER_PLAN, scene=Build(build_scene, plan=True, hand=hand))
    # the ring and pinky stay out of the twist
    config = replace(presets.screwdriver, ctrl_std=0.09 * np.where(env.component(Costs).twist, 1.0, 0.2))
    mpc, lead = SimMPC(config, env, task=plan), Lead(env, config.horizon_steps)
    print(f"planning {STEPS * env.dt:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for _ in range(STEPS // config.ctrl_steps):
        lead(env)  # the screw's goal is the quarter turn after next
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
    qpos = torch.stack(qpos).cpu().numpy()
    planned, turn = time.perf_counter() - start, env.sim.mjm.joint("turn").qposadr[0]
    hand_q = env.sim.mjm.joint("sink").qposadr[0]  # the hand's joints come first
    jitter = np.sqrt(np.mean(np.diff(qpos[::2, :hand_q], 2, axis=0) ** 2)) / 0.02**2  # 20 ms apart
    turned = (qpos[-1, turn] - qpos[0, turn]) / (2 * np.pi)
    print(f"planned in {planned:.0f} s; the screw turned {turned:.2f} times, jitter {jitter:.1f} rad/s^2")
    # runs differ on the GPU (7 turned it 0.46-2.2 times); on another hand it only has to run (dex_hands.csv)
    assert turned >= 0.25 or hand != "sharpa", f"the screw turned {turned:.3g} times"

    # --- viewer: replay the simulated motion ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    viewer = ViserMjcf(server, build_spec(hand).to_xml())
    for name in ("visual", "collision"):  # toggles: the drawn meshes, the collision shapes
        box = server.gui.add_checkbox(f"Show {name}", name == "visual")
        box.on_update(lambda _, b=box, n=name: setattr(viewer, f"show_{n}", b.value))
    while True:
        for k in range(0, STEPS, 2):
            viewer.update_qpos(qpos[k])
            time.sleep(2 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
