# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a palm-up hand tumbles a cube through 90 deg turns about x, y and z (LEAP: random), with no training.

Usage:
    uv run src/robokit/examples/optimization/sim_mpc/06_cube.py --hand wuji  # or sharpa, xhand, leap
"""

import time
from dataclasses import replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit import mdp
from robokit.env import Build, Env, Reward, Use
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.sim import build_sim
from robokit.tasks.dex import cube
from robokit.utils.visualize_utils import ViserMjcf
from robokit.xform.numpy import axis_angle_to_quaternion, quaternion_raw_multiply


SECONDS = 20.0
AXES = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]  # the goals turn about x, y and z in turn
MPC = {"wuji": presets.cube, "leap": presets.cube_leap}  # per hand, Wuji's for the others


def main(hand: str = "wuji"):
    """Plan 20 s for `hand` (`robokit.assets.robots.end_effectors.NAMES`), score it, then replay it in a viewer."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    plan, config = MPC.get(hand, MPC["wuji"]), replace(cube.CUBE, scene=Build(cube.build_scene, hand=hand))
    if hand == "leap":  # leap_cube's own setup, kept so the old task loses nothing: its step, its position cost `pos`
        components = {"costs": cube.Costs, "action": Use(mdp.ReferenceTarget, ref="costs.ctrl_ref"),
                      "quat": Use(mdp.CostReward, term="costs.quat"),
                      "position": Use(mdp.CostReward, term="costs.pos")}  # fmt: skip
        rewards = {k: Reward(mdp.CostReward.cost, weight=-1.0) for k in ("quat", "position")}
        config = replace(config, dt=cube.STARTS["leap"].timestep, components=components, rewards=rewards)
    env = Env(replace(config, rewards={}))  # it executes; the rollouts score
    s, mpc = env.component(cube.Costs).start, SimMPC(plan, env, config)
    steps = round(SECONDS / env.dt)
    n = len(s.q)  # the hand's joints; the cube's position and quaternion follow
    ref, a = wp.to_torch(env.component(cube.Costs).goal), env.sim.mjm.sensor("quat").adr[0]

    rng = np.random.default_rng(0)

    def turned(q_wxyz: np.ndarray, index: int) -> np.ndarray:  # 90 deg about the next axis
        while hand == "leap":  # leap_cube's own goals, kept so the old task loses nothing: uniform, 90 deg or more away
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            if 2 * np.arccos(min(abs(q @ q_wxyz), 1.0)) >= np.pi / 2:
                return q
        return quaternion_raw_multiply(axis_angle_to_quaternion(np.array(AXES[index % 3]) * np.pi / 2), q_wxyz)

    goal = turned(env.sim.data.qpos.numpy()[0, n + 3 : n + 7].astype(float), 0)
    ref[0, 0, a : a + 4] = torch.tensor(goal)
    print(f"planning {SECONDS:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, goals, reached = time.perf_counter(), [], [], []
    obs, _ = env.reset()
    for t0 in range(0, steps, plan.ctrl_steps):
        for action in mpc.get_action(obs)[: steps - t0]:
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        goals.extend([goal] * plan.ctrl_steps)
        q_wxyz = env.sim.data.qpos.numpy()[0, n + 3 : n + 7]
        if 2 * np.arccos(min(abs(q_wxyz @ goal), 1.0)) < 0.4:  # within 0.4 rad: the next goal
            reached.append(len(goals) * env.dt)
            goal = turned(goal, len(reached))
            ref[0, 0, a : a + 4] = torch.tensor(goal)
    planned = time.perf_counter() - start

    # --- score: goals, the slowest 5 s, drop, the deepest finger-finger overlap, and jitter ---
    qpos = torch.stack(qpos).cpu().numpy()
    slowest = np.histogram(reached, bins=np.arange(0, SECONDS + 0.1, 5))[0].min()
    dropped = bool(np.any(qpos[:, n + 2] < qpos[0, n + 2] - 0.15))  # off the hand; leap_cube drops its cube onto it
    # jitter is the joints' RMS acceleration at 50 Hz
    every = round(0.02 / env.dt)  # 50 Hz
    jitter = np.sqrt(np.mean(np.diff(qpos[::every, :n], 2, axis=0) ** 2)) / 0.02**2
    hand_only = cube.build_spec(hand)
    hand_only.geom("cube").contype = hand_only.geom("cube").conaffinity = 0
    check, overlap = build_sim(hand_only.compile(), "mujoco", 1, cpu_state=True), 0.0
    for q in qpos:
        check.data.qpos.assign(q[None])
        check.forward()
        overlap = max(overlap, -check.contacts()["dist"].min(initial=0.0))
    ok = len(reached) >= 5 and slowest >= 1 and not dropped and overlap <= 0.002
    if hand == "leap":  # leap_cube's own pass: 3 goals, never dropped
        ok = len(reached) >= 3 and not dropped
    print(f"cube ({hand}): {'pass' if ok else 'fail'}, {len(reached)} goals in {SECONDS:.0f} s, at least "
          f"{slowest} in every 5 s, finger overlap {1000 * overlap:.1f} mm, jitter {jitter:.2f} rad/s^2, "
          f"{'dropped' if dropped else 'never dropped'}")  # fmt: skip
    print(f"planned in {planned:.0f} s")
    # runs differ on the GPU: 4 of 15 stalled 5 s and the fewest goals were 5, so it asserts 4; other hands only run
    held = len(reached) >= 4 and not dropped and overlap <= 0.002
    assert held or hand != "wuji", f"cube ({hand}): {len(reached)} goals, {1000 * overlap:.3g} mm overlap, {dropped=}"

    # --- viewer: replay the simulated motion with the current goal as a ghost cube beside the hand ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    viewer = ViserMjcf(server, cube.build_spec(hand).to_xml())
    ghost = server.scene.add_frame("/goal", show_axes=False, position=np.add(s.cube_pos, (0.0, 0.13, 0.06)))
    for i, (axis, color) in enumerate(cube.FACES):
        dimensions, position = np.where(axis, 1e-3, 2 * s.half), (s.half - 5e-4) * np.array(axis)
        server.scene.add_box(f"/goal/{i}", color=color, dimensions=dimensions, position=position)
    while True:
        for k in range(0, steps, every):
            viewer.update_qpos(qpos[k])
            ghost.wxyz = goals[k]
            time.sleep(every * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
