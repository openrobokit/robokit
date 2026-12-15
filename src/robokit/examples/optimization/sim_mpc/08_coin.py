# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""A palm-down hand walks a 2-euro coin across its finger backs with SimMPC, flipping it at each finger."""

import time
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.env import Build, Env
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.sim import build_sim
from robokit.tasks.dex.coin import COIN, WALK, Costs, build_scene, build_spec
from robokit.utils.visualize_utils import ViserMjcf


@dataclass(frozen=True)
class Timing:
    """How long a flip takes, how far the plan's phase may lead the coin's, and how long the coin rests on a finger."""

    flip: float = 0.6
    """s per flip."""
    lead: float = 0.5
    """The plan's phase leads the coin's by at most this."""
    dwell: float = 0.1
    """s on a finger."""


TIMING = Timing()


class Flips:
    """Each plan's references: the coin's flip to its next goal on a phase that leads the coin's, and a feed-forward."""

    def __init__(self, env: Env):
        g, mjm, n = env.component(Costs).geometry, env.sim.mjm, env.num_envs
        self.owner, self.x0, self.lines, self.tops, self.slope, self.lanes, self.order, self.knuckles = (
            g[k] for k in ("owner", "x0", "lines", "tops", "slope", "lanes", "order", "knuckles")
        )
        self.grasp, self.c = g["grasp"].astype(np.float32), g["coin"]  # the commands, the coin's first qpos
        self.pos, self.nrm, self.coin = mjm.sensor("pos").adr[0], mjm.sensor("normal").adr[0], mjm.geom("coin").id
        self.ref = np.zeros((n, WALK.steps + WALK.horizon + 1, mjm.nsensordata), np.float32)
        self.ctrl_ref = np.tile(self.grasp, (n, WALK.steps + WALK.horizon + 1, 1))
        self.clock, self.goal, self.rows = 0, np.zeros(n, int), np.arange(n)
        self.s, self.s_coin = np.zeros(n), np.zeros(n)  # the plan's phase and the coin's

    def flip_ref(self, k: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The coin's centre and face normal in crossing `k` (goal k to k + 1) at phase `u` of the flip shape."""
        rows, lanes, tops, order = self.rows[:, None], self.lanes, self.tops, self.order
        a, b = np.take(order, k % len(order))[:, None], np.take(order, (k + 1) % len(order))[:, None]
        go, lift, roll = (np.interp(np.clip(u, 0, 1), WALK.keys[0], WALK.keys[i]) for i in (1, 2, 3))
        y = lanes[rows, a] + (lanes[rows, b] - lanes[rows, a]) * go
        z = tops[rows, a] + (tops[rows, b] - tops[rows, a]) * go + lift
        roll, sl = np.pi * a + np.sign(b - a) * roll, self.slope[:, None]  # the face normal tips the way the coin goes
        normal = np.stack([np.cos(roll) * np.sin(sl), -np.sin(roll), np.cos(roll) * np.cos(sl)], -1)
        return np.stack(np.broadcast_arrays(self.x0[:, None], y, z), -1), normal

    def __call__(self, env: Env, steps: int = 0):
        """After `steps` more env steps (0: none yet), advance each goal and phase, then write the references on."""
        rows, goal, s, s_coin, lanes, dt = self.rows, self.goal, self.s, self.s_coin, self.lanes, env.dt
        order, last = self.order, 2 * len(self.order)  # two round trips
        if steps:  # a goal is reached when its finger pushes on the coin, within 6 mm of its line, 45 deg of its face
            self.clock += steps
            data, coin = env.sim.data, self.coin
            c, n = data.qpos.numpy()[:, self.c : self.c + 3], data.sensordata.numpy()[:, self.nrm : self.nrm + 3]
            m = int(data.nacon.numpy()[0])
            pair, world = data.contact.geom.numpy()[:m], data.contact.worldid.numpy()[:m]
            hit = (pair == coin).any(1) & (data.contact.dist.numpy()[:m] < WALK.skin)
            touching = np.zeros((len(rows), 6), bool)
            touching[world[hit], self.owner[np.where(pair[hit, 0] == coin, pair[hit, 1], pair[hit, 0])]] = True
            a, b = np.take(order, goal % len(order)), np.take(order, (goal + 1) % len(order))
            reached = touching[rows, b + 1] & (np.abs(c[:, 1] - self.lines[rows, b]) <= 0.006)
            reached &= np.where(goal % 2, 1.0, -1.0) * n[:, 2] >= np.cos(np.pi / 4)
            # the coin's phase: the lesser of what its progress across and its roll reach on the flip shape
            go = (c[:, 1] - lanes[rows, a]) / (lanes[rows, b] - lanes[rows, a])
            roll = np.arccos(np.clip((n * self.flip_ref(goal, np.zeros((len(rows), 1)))[1][:, 0]).sum(1), -1, 1))
            s_coin[:] = np.minimum(
                np.interp(go, WALK.keys[1], WALK.keys[0]), np.interp(roll, WALK.keys[3], WALK.keys[0])
            )
            s[:] = np.minimum(s + steps * dt / TIMING.flip, s_coin + TIMING.lead)
            goal[:] += reached & (goal < last)
            s[:] = np.where(reached, -TIMING.dwell / TIMING.flip, s)
            s[:] = np.where(goal >= last, -1.0, s)  # after two round trips, hold the coin face up on the index
            s_coin[:] = np.where(reached, s, s_coin)
        clock, window = self.clock, slice(self.clock, self.clock + WALK.horizon + 1)
        u = np.minimum(s[:, None] + dt / TIMING.flip * np.arange(WALK.horizon + 1), (s_coin + TIMING.lead)[:, None])
        centre, normal = self.flip_ref(goal, u)
        self.ref[:, window, self.pos : self.pos + 3], self.ref[:, window, self.nrm : self.nrm + 3] = centre, normal
        env.component(Costs).sensor_ref.assign(self.ref)
        # feed-forward over the flip (flexion, side swing): the finger the coin leaves rises, the one it lands on dips
        a, b = np.take(order, goal % len(order)), np.take(order, (goal + 1) % len(order))
        bump = np.sin(np.pi * np.clip(u, 0, 1))[..., None]
        target = np.tile(self.grasp, (len(rows), WALK.horizon + 1, 1))
        for i in rows:  # a missing side swing (-1) gets + 0
            target[i][:, self.knuckles[a[i]]] += bump[i] * [-0.3, 0.0]
            target[i][:, self.knuckles[b[i]]] += bump[i] * [0.06, 0.0]
        prev = self.ctrl_ref[:, max(clock - 1, 0)]
        for t in range(WALK.horizon + 1):  # eased in over 50 ms
            prev = self.ctrl_ref[:, clock + t] = prev + (target[:, t] - prev) * 0.1
        env.component(Costs).ctrl_ref.assign(self.ctrl_ref)


def main(seeds: int = 1, seed0: int = 0, hand: str = "sharpa"):
    """Plan `seeds` seeds from `seed0` at once with `hand` (`end_effectors.NAMES`), score each, and replay the first."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    scene = Build(build_scene, seeds=seeds, seed0=seed0, hand=hand)
    env = Env(replace(COIN, num_envs=seeds, rewards={}, scene=scene))
    model, dt = env.sim.mjm, env.dt
    # a whole flip (0.88 s) a plan; the weak distal joints need twice the noise to move a fingertip
    config = replace(presets.coin, ctrl_std=np.where(model.actuator_gainprm[:, 0] < 2, 0.24, 0.12), seed=seed0)
    # planned on the capsules and the coin, with a capped solver; executed on every shape
    plan = replace(COIN, scene=Build(build_scene, seeds=seeds, seed0=seed0, plan=True, hand=hand))
    mpc = SimMPC(config, env, task=plan)
    flips = Flips(env)
    flips(env)
    print(f"planning {WALK.steps * dt:.0f} s of motion (the first plan compiles kernels) ...")
    start, qpos, qvel, ctrl, sensordata = time.perf_counter(), [], [], [], []
    obs, _ = env.reset()
    for _ in range(WALK.steps // config.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos.clone())
            qvel.append(env.sim.data.torch.qvel.clone())
            obs, *_ = env.step(action)
            ctrl.append(env.sim.data.torch.ctrl.clone())
            sensordata.append(env.sim.data.torch.sensordata.clone())
        flips(env, config.ctrl_steps)
    print(f"planned in {time.perf_counter() - start:.0f} s")
    qpos, qvel, ctrl, sensordata = (torch.stack(x, 1).cpu().numpy() for x in (qpos, qvel, ctrl, sensordata))

    # --- score each seed on the executed shapes, where a hand part touches the coin if it pushes over 2 mN ---
    hand_only = build_spec(hand=hand)
    hand_only.geom("coin").contype = hand_only.geom("coin").conaffinity = 0
    passed, coin, owner, fewest = 0, flips.coin, flips.owner, WALK.steps
    order, y, z = flips.order, flips.c + 1, flips.c + 2  # the goals' fingers; the coin's y and z in qpos
    L = len(order)  # goals in a round trip
    check = build_sim(hand_only.compile(), "mujoco", 1, cpu_state=True)
    forward = build_sim(model, "mujoco", 1, cpu_state=True)
    for b in range(seeds):
        q, n, T = qpos[b], sensordata[b, :, flips.nrm : flips.nrm + 3], WALK.steps
        touch, overlap, pierce, free = np.zeros((T, 6), bool), 0.0, 0.0, np.zeros(T, int)
        for t in range(T):
            forward.data.qpos.assign(q[t][None])
            forward.data.qvel.assign(qvel[b, t][None])
            forward.data.ctrl.assign(ctrl[b, t][None])
            forward.forward()
            con = forward.contacts()
            for (g1, g2), dist, force in zip(con["geom"], con["dist"], con["force"]):
                if coin in (g1, g2):
                    touch[t, owner[g1 + g2 - coin]] |= force[0] > 0.002
                    pierce = max(pierce, -dist)
            check.data.qpos.assign(q[t][None])
            check.forward()
            overlap = max(overlap, -check.contacts()["dist"].min(initial=0.0))
            free[t] = 0 if touch[t].any() else free[t - 1] + 1
        # a drop is 0.3 s with no push or the coin 5 cm below its start
        drop = np.flatnonzero((free * dt >= 0.3) | (q[:, z] - q[0, z] < -0.05))
        k, reach, lines = 0, [0], flips.lines[b]
        for t in range(T):
            f = order[(k + 1) % L]
            if touch[t, f + 1] and abs(q[t, y] - lines[f]) <= 0.006 and (-1) ** (k + 1) * n[t, 2] >= np.sqrt(0.5):
                k, reach = k + 1, [*reach, t]
        # each goal's face is its flattest normal while it holds
        flat = []
        for j, (t0, t1) in enumerate(zip(reach, [*reach[1:], T])):
            f = order[j % L]
            ok = touch[t0:t1, f + 1] & (np.abs(q[t0:t1, y] - lines[f]) <= 0.006)
            flat.append(n[t0 + np.where(ok, (-1) ** j * n[t0:t1, 2], -2.0).argmax()])
        turns = [float(np.degrees(np.arccos(np.clip(u @ v, -1, 1)))) for u, v in zip(flat, flat[1:])]
        jitter = np.sqrt(np.mean(np.diff(q[::4, : flips.c], 2, axis=0) ** 2)) / 0.02**2
        trip = k >= L and min(turns[:L]) >= 150 and pierce <= 0.002 and (drop[:1] > reach[L]).all()
        ok = bool(trip and jitter <= 5 and overlap <= 0.001)
        passed, fewest = passed + ok, min(fewest, k)
        print(f"seed {seed0 + b}: {'pass' if ok else 'fail'}; {k} goals, turns {np.round(turns)}, coin "
              f"{1000 * pierce:.1f} mm in, jitter {jitter:.1f} rad/s^2, overlap {1000 * overlap:.1f} mm")  # fmt: skip
    print(f"{passed}/{seeds} seeds pass")
    # its own pass is rare (4 of 12 seeds in the mpc_general claims), but each flips the coin twice; other hands run
    assert fewest >= 2 or hand != "sharpa", f"a seed flipped the coin {fewest} times"
    if seeds > 1:
        return

    # --- viewer: replay the simulated motion ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    viewer = ViserMjcf(server, build_spec(hand=hand).to_xml())
    while True:
        for k in range(0, WALK.steps, 4):
            viewer.update_qpos(qpos[0, k])
            time.sleep(4 * dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
