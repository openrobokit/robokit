# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""SimMPC: two hands lift an ARCTIC notebook and turn its cover, tracking the clip retargeted to them."""

import importlib
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro
import viser
import warp as wp

from robokit.assets.datasets import FPS, arctic
from robokit.assets.robots.end_effectors import hand_module, physics_spec
from robokit.env import Build, Env
from robokit.geom import WarpScene
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.sim_mpc import SimMPC, presets
from robokit.robo import Robot
from robokit.tasks.dex.hoi_tracking import HOI_TRACKING, Reference, build_scene
from robokit.utils.visualize_utils import ViserMjcf
from robokit.xform.numpy import matrix_to_euler_angles, quaternion_to_matrix


MPC = presets.hand_retargeting
CLIP, FRAMES = "s05/notebook_use_01", slice(305, 380)  # 2.5 s: both hands lift the notebook, the left opens it


def main(save: Optional[Path] = None, hand: str = "sharpa"):
    """Retarget the clip to `hand` (sharpa or wuji: a left MJCF) and track it; optionally save the rollout."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    # --- retarget: the right hand around the notebook's base, the left around its cover, each in that part's frame ---
    humans, parts = arctic.load_clip(CLIP, objects=True, side="both")  # ARCTIC_DIR, else MPI's zips
    parts = [(mesh, T[FRAMES]) for mesh, T in parts]  # the base, then the cover
    assets = hand_module(hand)
    preset = importlib.import_module(f"robokit.helpers.hand_retargeting.presets.{hand}")
    qpos = []  # each hand's base position, angles and joints
    for side, (mesh, T), suffix in zip(("right", "left"), parts, ("", "_left")):
        robot = Robot.load(str(getattr(assets, f"URDF_PATH_{side.upper()}")), load_collision_spheres=True,
                           collision_spheres_path=str(getattr(assets, f"COLLISION_SPHERE_PATH_{side.upper()}")))  # fmt: skip
        scene = WarpScene(1, device=wp.get_device()).add("mesh", [mesh.convex_hull], np.array([0, 1]), np.eye(4)[None])
        config, spec = getattr(preset, f"offline_object_collision{suffix}"), getattr(preset, f"spec{suffix}")
        human = humans[side]
        packed = HandRetargeterOffline(config, robot, spec, scene=scene).solve_clips(
            [human["keypoints"][FRAMES]], [human["q_wxyz_world_wrist"][FRAMES]], [T], [0]
        )[0]
        angles = np.unwrap(matrix_to_euler_angles(quaternion_to_matrix(packed[:, 3:7]), "rxyz"), axis=0)
        qpos.append(np.c_[packed[:, :3], angles, packed[:, 7:]])

    # --- physics: both hands' physics MJCFs, the base and cover free on a floor, joined by two points on the axis ---
    hands = physics_spec(assets, ("right", "left"))
    ref = {"qpos": np.concatenate([*qpos, *(T for _, T in parts)], axis=1), "dt": 1 / FPS}
    scene = Build(
        build_scene,
        scenes=[hands],
        references=[ref],
        objects=[[mesh for mesh, _ in parts]],
        up=arctic.UP,
        articulation=[arctic.articulation(CLIP, parts)],
    )  # the cover turns about the base's z axis, through its origin
    task = replace(HOI_TRACKING, scene=scene)
    env = Env(replace(task, rewards={}))  # it executes; the rollouts score
    mpc = SimMPC(MPC, env, task)
    qpos_ref = env.component(Reference).qpos_ref[0]  # per 10 ms step
    steps = len(qpos_ref) // MPC.ctrl_steps * MPC.ctrl_steps
    obj = env.sim.mjm.jnt_qposadr[-2]  # the base's free joint, then the cover's
    print(f"planning {steps / 100:.1f} s of {CLIP} (the first plan compiles kernels) ...")
    start, qpos = time.perf_counter(), []
    obs, _ = env.reset()
    for t0 in range(0, steps, MPC.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos[0].clone())
            obs, *_ = env.step(action)
        print(f"  t={t0 / 100:.1f} s: cost {mpc.costs.numpy()[-1, 0, 0]:.3f}")
    qpos = torch.stack(qpos).cpu().numpy()

    # --- check: SPIDER's success within 10 cm and 0.5 rad, the object held up, and the lid tracking the human's ---
    q, q_ref = qpos[:, obj + 3 : obj + 7], qpos_ref[:steps, obj + 3 : obj + 7]
    position = np.linalg.norm(qpos[:, obj : obj + 3] - qpos_ref[:steps, obj : obj + 3], axis=1)
    rotation = 2 * np.arccos(np.clip(np.abs(np.sum(q * q_ref, 1)), 0, 1))
    lid, lid_ref = qpos[:, obj + 10 : obj + 14], qpos_ref[:steps, obj + 10 : obj + 14]  # the cover's rotation
    lid_error = 2 * np.arccos(np.clip(np.abs(np.sum(lid * lid_ref, 1)), 0, 1))
    dropped = bool(np.any(qpos[:, obj + 2] < qpos_ref[:steps, obj + 2] - 0.1))  # 10 cm under the human's
    ok = position.mean() <= 0.1 and rotation.mean() <= 0.5 and not dropped
    print(
        f"notebook: {'pass' if ok else 'fail'}, "
        f"{'dropped' if dropped else 'held up'}, mean/max error {100 * position.mean():.1f}/{100 * position.max():.1f} "
        f"cm, {rotation.mean():.2f}/{rotation.max():.2f} rad, lid {lid_error.mean():.2f}/{lid_error.max():.2f} rad"
    )
    print(f"planned in {time.perf_counter() - start:.1f} s")
    assert ok, f"notebook off the clip: {100 * position.mean():.3g} cm, {rotation.mean():.3g} rad, dropped {dropped}"

    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        (save / "scene.xml").write_text(env.scene.model[0].to_xml())
        np.savez(save / "rollout.npz", qpos=qpos, qpos_ref=qpos_ref[:steps], frame=np.arange(len(qpos)),
                 frame_dt=env.dt)  # fmt: skip
        return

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
