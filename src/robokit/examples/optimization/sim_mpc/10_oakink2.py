# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""One hand tracks retargeted OakInk-v2 clips at once with batched SimMPC, each with its own object."""

import importlib
import time
from dataclasses import replace

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.assets.datasets import FPS, fill_tracks, oakink2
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
CLIPS = {
    "scene_01__A003++seq__0a5ecad7fcf381a6d0a7__2023-04-16-11-15-40": 1320,
    "scene_01__A003++seq__263ad4d9bbcceec34ac5__2023-04-15-11-11-40": 1725,
}
"""Each clip's first frame: the right hand reaches for an object and lifts it, in 3.5 s (`FRAMES`)."""
FRAMES = 105


def main(hand: str = "sharpa"):
    """Plan and replay the clips on `hand`: sharpa, wuji, xhand or leap."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    # --- retarget: each human hand around its object (the one nearest the palm), in the object's frame ---
    clips = []
    for name, first in CLIPS.items():
        humans, objects = oakink2.load_clip(name, objects=True)
        keypoints = humans["right"]["keypoints"][first : first + FRAMES]
        tracks = fill_tracks([(mesh, T[first : first + FRAMES]) for mesh, T in objects])
        mesh, T = min(tracks, key=lambda track: np.linalg.norm(track[1][:, :3] - keypoints[:, 9], axis=1).mean())
        quats = humans["right"]["q_wxyz_world_wrist"][first : first + FRAMES]
        clips.append((keypoints, quats, mesh.convex_hull, T))  # the hull: the hand around what it will touch
    assets = hand_module(hand)
    preset = importlib.import_module(f"robokit.helpers.hand_retargeting.presets.{hand}")
    robot = Robot.load(str(assets.URDF_PATH_RIGHT), load_collision_spheres=True,
                       collision_spheres_path=str(assets.COLLISION_SPHERE_PATH_RIGHT))  # fmt: skip
    meshes, n = [c[2] for c in clips], len(clips)
    scene = WarpScene(n, device=wp.get_device()).add("mesh", meshes, np.arange(n + 1), np.tile(np.eye(4), (n, 1, 1)))
    retargeter = HandRetargeterOffline(preset.offline_object_collision, robot, preset.spec, scene=scene)
    solved = retargeter.solve_clips([c[0] for c in clips], [c[1] for c in clips], [c[3] for c in clips], range(n))

    # --- physics: each clip's hand (its physics MJCF) and object on a floor, in its own worlds, at once ---
    references = []
    for packed, (_, _, _, T) in zip(solved, clips):
        angles = np.unwrap(matrix_to_euler_angles(quaternion_to_matrix(packed[:, 3:7]), "rxyz"), axis=0)
        references.append({"qpos": np.c_[packed[:, :3], angles, packed[:, 7:], T], "dt": 1 / FPS})
    scene = Build(build_scene, scenes=[assets.PHYSICS_MJCF_RIGHT] * n, references=references,
                  objects=[[c[2]] for c in clips], up=oakink2.UP)  # fmt: skip
    task = replace(HOI_TRACKING, num_envs=n, scene=scene)
    env = Env(replace(task, rewards={}))  # one world per clip
    mpc = SimMPC(MPC, env, task)
    qpos_ref = env.component(Reference).qpos_ref  # (clips, steps, nq): the clips are as long
    steps = qpos_ref.shape[1] // MPC.ctrl_steps * MPC.ctrl_steps
    print(f"planning {steps / 100:.1f} s of {n} clips at once (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos.clone())
            obs, *_ = env.step(action)
        print(f"  t={t0 / 100:.1f} s: costs", *[f"{c:.3f}" for c in mpc.costs.numpy()[-1, :, 0]])
    qpos = torch.stack(qpos, 1).cpu().numpy()  # (clips, steps, nq)
    print(f"planned in {time.perf_counter() - start:.0f} s")
    errors = []  # each clip's mean
    for k, (q, ref) in enumerate(zip(qpos, qpos_ref)):
        error = np.linalg.norm(q[:, -7:-4] - ref[:steps, -7:-4], axis=1)
        errors.append(error.mean())
        print(f"clip {k}: object position error {100 * error.mean():.1f} cm mean, {100 * error.max():.1f} max")
    assert np.mean(errors) <= 0.09, f"the objects' position error averages {100 * np.mean(errors):.3g} cm"

    # --- viewer: the clips side by side, replaying the simulated motion or the kinematic reference ---
    server = viser.ViserServer()
    print("replaying; Ctrl+C to stop")
    reference = server.gui.add_checkbox("Show kinematic reference", False)
    server.scene.set_up_direction(oakink2.UP)
    viewers = []
    for b, spec in enumerate(env.scene.model):
        x, _, z = qpos_ref[b, 0, -7:-4]
        server.scene.add_frame(f"/clip{b}", position=(0.5 * b - x, 0.0, -z), show_axes=False)
        floor = (x, spec.geom("floor").pos[1], z)
        server.scene.add_grid(f"/clip{b}/floor", width=0.4, height=0.4, plane="xz", position=floor)
        viewers.append(ViserMjcf(server, spec.to_xml(), root_node_name=f"/clip{b}"))
    while True:
        for k in range(0, steps, 2):
            for viewer, q, ref in zip(viewers, qpos, qpos_ref):
                viewer.update_qpos(ref[k] if reference.value else q[k])
            time.sleep(2 * env.dt)
        time.sleep(1.0)  # hold the last frame before replaying


if __name__ == "__main__":
    tyro.cli(main)
