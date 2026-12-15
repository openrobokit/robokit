# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: a palm-down hand (a Sharpa Wave by default) unscrews a bottle cap in 60 deg twists, with no training.

Usage:
    uv run src/robokit/examples/optimization/sim_mpc/09_cap.py --hand leap
"""

import time
from dataclasses import dataclass, replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.assets.robots import end_effectors
from robokit.env import Build, Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.sim import build_sim
from robokit.tasks.dex.cap import CAP, UNSCREW, Costs, build_scene, build_spec
from robokit.utils.visualize_utils import ViserMjcf


@dataclass(frozen=True)
class Twist:
    """Each twist: 60 deg over 0.45 s of every 0.8 s; 14 in all."""

    step: float = np.radians(60)
    period: float = 0.8
    turn: float = 0.45
    count: int = 14


TWIST = Twist()

MPC = presets.cap


def reference(phase: np.ndarray) -> np.ndarray:
    """The cap's planned turn, rad, at each phase, s: TWIST.count minimum-jerk twists, each held while fingers reset."""
    k = np.minimum(phase // TWIST.period, TWIST.count)
    u = np.clip((phase - k * TWIST.period) / TWIST.turn, 0, 1)
    return TWIST.step * (k + (k < TWIST.count) * u**3 * (10 - 15 * u + 6 * u**2))


def main(seeds: int = 1, seed0: int = 0, hand: str = "sharpa"):
    """Plan `seeds` seeds from `seed0` at once with `hand` (`end_effectors.NAMES`), score each, and replay the first."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    env = Env(replace(CAP, num_envs=seeds, rewards={}, scene=Build(build_scene, seeds=seeds, seed0=seed0, hand=hand)))
    # planned on the fingers, cap and bottle, with a capped solver; executed on every shape
    plan = replace(CAP, scene=Build(build_scene, seeds=seeds, seed0=seed0, plan=True, hand=hand))
    costs = env.component(Costs)
    specs, models, states = costs.specs, costs.models, costs.states
    model, dt, h = models[0], env.dt, end_effectors.hand_module(hand)
    owner = end_effectors.finger_of(h, model)[model.jnt_bodyid[model.actuator_trnid[:, 0]]]  # each actuator's finger
    std = np.where(np.isin(owner, [0, 1, 2]), 0.09, 0.09 * 0.2)  # the thumb, index and middle at full noise
    mpc = SimMPC(replace(MPC, ctrl_std=std, seed=seed0), env, task=plan)

    # --- the cap's turn on a phase clock, the twisting tips at the rim's height ---
    turn, tips = model.sensor("turn").adr[0], [model.sensor(f).adr[0] + 2 for f in UNSCREW.fingers[:3]]
    tip_ids = [model.body(h.DEX_TIPS_RIGHT[f][0]).id for f in UNSCREW.fingers[:3]]
    starts = [build_sim(m, "mujoco", 1, cpu_state=True, data=s) for m, s in zip(models, states)]  # their poses
    height = np.array([start.data.xpos.numpy()[0, tip_ids, 2] for start in starts])
    qturn, n = model.jnt_qposadr[model.joint("turn").id], model.nu  # the hand's joints first, one per actuator
    first, phase = np.array([s["qpos"][qturn] for s in states]), np.zeros(seeds)
    ref = costs.sensor_ref.numpy()  # a host copy the lead writes, then sends

    def lead(clock: int):
        p = phase[:, None] + dt * np.arange(UNSCREW.horizon + 1)
        ref[:, clock : clock + UNSCREW.horizon + 1, turn] = first[:, None] + reference(p)
        lift = reference(p)[..., None] * 0.003 / (2 * np.pi)  # the cap rises 3 mm a turn; the tips stay at its rim
        ref[:, clock : clock + UNSCREW.horizon + 1, tips] = height[:, None] + lift
        costs.sensor_ref.assign(ref)

    lead(0)
    print(f"planning {UNSCREW.steps * dt:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, qvel, ctrl = time.perf_counter(), [], [], []
    obs, _ = env.reset()
    for clock in range(0, UNSCREW.steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos.clone())
            qvel.append(env.sim.data.torch.qvel.clone())
            obs, *_ = env.step(action)
            ctrl.append(env.sim.data.torch.ctrl.clone())
        angle = (
            env.sim.data.qpos.numpy()[:, qturn] - first
        )  # the phase advances unless the cap lags it by over 0.35 rad
        phase[reference(phase + MPC.ctrl_steps * dt) <= angle + 0.35] += MPC.ctrl_steps * dt
        lead(clock + MPC.ctrl_steps)
    print(f"planned in {time.perf_counter() - start:.0f} s")
    qpos, qvel, ctrl = (torch.stack(x, 1).cpu().numpy() for x in (qpos, qvel, ctrl))

    # --- score each seed's executed shapes with CPU MuJoCo: depths into the cap and bottle, and finger contacts ---
    names = [f"{model.body(model.geom_bodyid[g]).name} {model.geom(g).name}"
             for g in range(model.ngeom)]  # its body's name and its own, as the task groups them  # fmt: skip
    finger = [next((i for i, f in enumerate(UNSCREW.fingers) if f"_{f}_" in n), -1) for n in names]
    objects = {model.geom(n).id for n in ("cap", "bottle_body", "bottle_neck", "bottle_ring")}
    cap_geom = model.geom("cap").id
    hand_only = build_spec(hand=hand)
    for geom in hand_only.geoms:
        if geom.name.startswith(("cap", "bottle")):
            geom.contype = geom.conaffinity = 0
    check, passed = build_sim(hand_only.compile(), "mujoco", 1, cpu_state=True), 0
    for b in range(seeds):
        q, forward = qpos[b], build_sim(models[b], "mujoco", 1, cpu_state=True)
        depth, overlap, touches = {"cap": 0.0, "bottle": 0.0}, 0.0, 0
        for t in range(UNSCREW.steps):
            check.data.qpos.assign(q[t][None])
            check.forward()
            con = check.contacts()
            for (g1, g2), dist in zip(con["geom"], con["dist"]):
                overlap, f1, f2 = max(overlap, -dist), finger[g1], finger[g2]
                touches += f1 > 0 and f2 > 0 and f1 != f2  # two of the four fingers touch
            if t % 2 == 0:
                forward.data.qpos.assign(q[t][None])
                forward.data.qvel.assign(qvel[b, t][None])
                forward.data.ctrl.assign(ctrl[b, t][None])
                forward.forward()
                con = forward.contacts()
                for (g1, g2), dist in zip(con["geom"], con["dist"]):
                    if g1 in objects or g2 in objects:
                        key = "cap" if cap_geom in (g1, g2) else "bottle"
                        depth[key] = max(depth[key], -dist)
        net = q[-1, qturn] - q[0, qturn]
        jitter = np.sqrt(np.mean(np.diff(q[::4, :n], 2, axis=0) ** 2)) / 0.02**2
        error = np.degrees(np.median(np.abs(q[:, qturn] - ref[b, : UNSCREW.steps, turn])))  # to the planner's reference
        ok = bool(net >= 4 * np.pi and max(depth.values()) <= 0.002 and jitter <= 5 and overlap <= 0.001)
        ok &= bool(error <= 15 and touches == 0)
        passed += ok
        print(f"seed {seed0 + b}: {'pass' if ok else 'fail'}; {net / (2 * np.pi):.2f} turns, {error:.1f} deg off, "
              f"cap {1000 * depth['cap']:.1f} mm and bottle {1000 * depth['bottle']:.1f} mm in, jitter {jitter:.1f} "
              f"rad/s^2, overlap {1000 * overlap:.1f} mm, {touches} finger touches")  # fmt: skip
    print(f"{passed}/{seeds} seeds pass")
    # the task holds its results on its original hand; another only has to run (dex_hands.csv)
    assert passed == seeds or hand != "sharpa", f"{seeds - passed} of {seeds} seeds fail"
    if seeds > 1:
        return

    # --- viewer: replay the simulated motion ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    viewer = ViserMjcf(server, specs[0].to_xml())
    while True:
        for k in range(0, UNSCREW.steps, 4):
            viewer.update_qpos(qpos[0, k])
            time.sleep(4 * dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
