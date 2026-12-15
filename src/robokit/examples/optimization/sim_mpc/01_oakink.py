# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""Make a hand lift an OakInk object with SimMPC, tracking a human clip that robokit retargets kinematically."""

import importlib
import time
from dataclasses import replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.assets.datasets import FPS, fill_tracks, oakink
from robokit.assets.robots.end_effectors import hand_module
from robokit.env import Build, Env
from robokit.geom import WarpScene
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.robo import Robot
from robokit.tasks.dex.hoi_tracking import HOI_TRACKING, Reference, build_scene
from robokit.utils.visualize_utils import ViserMjcf
from robokit.xform.numpy import matrix_to_euler_angles, quaternion_to_matrix


MPC = presets.hand_retargeting
CLIP = "S10003_0002_0003__2021-09-28-13-18-13__0"  # a hand reaches for an object and lifts it 29 cm: 1.7 s


def main(hand: str = "sharpa"):
    """Plan and replay the clip on `hand`: sharpa, wuji, xhand or leap."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    # --- retarget: the human hand around its object (the one nearest the palm), in the object's frame ---
    humans, objects = oakink.load_clip(CLIP, objects=True)
    keypoints, quats = humans["right"]["keypoints"], humans["right"]["q_wxyz_world_wrist"]
    palm = lambda track: np.linalg.norm(track[1][:, :3] - keypoints[:, 9], axis=1).mean()
    mesh, T_world_object = min(fill_tracks(objects), key=palm)
    mesh = mesh.convex_hull  # as the physics' object: the hand around what it will touch
    assets = hand_module(hand)
    preset = importlib.import_module(f"robokit.helpers.hand_retargeting.presets.{hand}")
    robot = Robot.load(str(assets.URDF_PATH_RIGHT), load_collision_spheres=True,
                       collision_spheres_path=str(assets.COLLISION_SPHERE_PATH_RIGHT))  # fmt: skip
    scene = WarpScene(1, device=wp.get_device()).add("mesh", [mesh], np.array([0, 1]), np.eye(4)[None])
    retargeter = HandRetargeterOffline(preset.offline_object_collision, robot, preset.spec, scene=scene)
    packed = retargeter.solve_clips([keypoints], [quats], [T_world_object], [0])[0].astype(float)

    # --- physics: the hand's physics MJCF (on six base joints) and the object on a floor, tracking the clip ---
    angles = np.unwrap(matrix_to_euler_angles(quaternion_to_matrix(packed[:, 3:7]), "rxyz"), axis=0)
    ref = {"qpos": np.c_[packed[:, :3], angles, packed[:, 7:], T_world_object], "dt": 1 / FPS}
    scene = Build(build_scene, scenes=[assets.PHYSICS_MJCF_RIGHT], references=[ref], objects=[[mesh]], up=oakink.UP)
    task = replace(HOI_TRACKING, scene=scene)
    env = Env(replace(task, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, task)
    qpos_ref = env.component(Reference).qpos_ref[0]  # per 10 ms step
    steps = len(qpos_ref) // MPC.ctrl_steps * MPC.ctrl_steps
    print(f"planning {steps / 100:.1f} s of {CLIP} (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        if t0 % 50 == 0:
            print(f"  t={t0 / 100:.1f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    qpos = torch.stack(qpos).cpu().numpy()

    # --- check: SPIDER's success, a mean object error within 10 cm and 0.5 rad ---
    q, q_ref = qpos[:, -4:], qpos_ref[:steps, -4:]
    position = np.linalg.norm(qpos[:, -7:-4] - qpos_ref[:steps, -7:-4], axis=1).mean()
    rotation = np.mean(2 * np.arccos(np.clip(np.abs(np.sum(q * q_ref, 1)), 0, 1)))
    lift = qpos[:, -5].max() - qpos_ref[0, -5]
    ok = position <= 0.1 and rotation <= 0.5
    print(
        f"object: {'pass' if ok else 'fail'}, lifted {100 * lift:.1f} cm, "
        f"mean error {100 * position:.1f} cm (<= 10) and {rotation:.2f} rad (<= 0.5)"
    )
    print(f"planned in {time.perf_counter() - start:.0f} s")
    assert ok, f"object off the clip: {100 * position:.3g} cm, {rotation:.3g} rad mean"

    # --- viewer: replay the simulated motion, or the kinematic reference it tracks ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    server.scene.add_grid("/ground", width=1.0, height=1.0)
    reference = server.gui.add_checkbox("Show kinematic reference", False)
    viewer = ViserMjcf(server, env.scene.model[0].to_xml())
    while True:
        for k in range(0, steps, 2):
            viewer.update_qpos(qpos_ref[k] if reference.value else qpos[k])
            time.sleep(2 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
