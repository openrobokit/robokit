# pyright: reportArgumentType=false
"""MPPI replans toward a draggable goal every tick, warm-started from the last plan."""

import threading
import time

import numpy as np
import trimesh
import viser
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from viser.extras import ViserUrdf

from robokit.assets.robots.arms import franka_panda
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import PlanState, SegmentMotionPlanner, presets
from robokit.robo import Robot


def main():
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    urdf = load_robot_description("panda_description")

    # --- scene: one box obstacle that the loop mutates in place ---
    half = np.full((1, 3), 0.06, np.float32)
    T_world_box = np.eye(4, dtype=np.float32)[None]
    T_world_box[0, :3, 3] = (0.45, 0.3, 0.45)
    scene = WarpScene(1, device).add("box", half, poses=wp.from_numpy(T_world_box, dtype=wp.mat44, device=device))

    # --- planner ---
    robot = Robot.load(urdf, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH)
    start_q = robot.spec.midrange_q.astype(np.float32)
    planner = SegmentMotionPlanner(
        presets.pose_mppi,
        robot,
        "panda_hand",
        scene=scene,
        device=device,
    )

    # --- check: following the plans to the initial goal for 3 s reaches it, clear of the box ---
    T_world_target = np.array([0.45, 0.0, 0.35, 0, 1, 0, 0], np.float32)
    seed = robot.state(q=wp.array(start_q[None], dtype=wp.float32, device=device))
    target_q = planner.ik.solve_numpy(T_world_target, init_state=seed, rest_state=seed).q.numpy()[0]
    cur_q, state = start_q.copy(), PlanState()
    for _ in range(100):
        res = planner.solve_numpy(cur_q, T_world_target=T_world_target, target_q=target_q, state=state)
        cur_q = res.q_traj[0, 1].copy()
    m = planner.compute_metrics_numpy(
        res.q_traj,
        T_world_target=T_world_target,
        position_threshold_m=1e-3,
        orientation_threshold_rad=5e-3,
        penetration_threshold_mm=1.0,
    )
    assert m.success.all(), (
        f"goal {m.position_error_m.max():.3g} m, {m.orientation_error_rad.max():.3g} rad; penetration {m.penetration_mm.max():.3g} mm"
    )

    # --- viewer ---
    server = viser.ViserServer()
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")
    urdf_vis.update_cfg(start_q)
    target = server.scene.add_transform_controls(
        "/target", scale=0.2, position=T_world_target[:3], wxyz=T_world_target[3:]
    )
    obstacle = server.scene.add_transform_controls("/obstacle", scale=0.2, position=(0.45, 0.3, 0.45))
    server.scene.add_mesh_trimesh("/obstacle/mesh", trimesh.creation.box((0.12,) * 3))
    timing = server.gui.add_number("Tick (ms)", 0.001, disabled=True)

    cur_q, state = start_q.copy(), PlanState()
    target_changed = threading.Event()
    target.on_update(lambda _: target_changed.set())

    while True:
        t0 = time.perf_counter()

        # --- update scene & target ---
        T_world_box[0, :3, 3] = obstacle.position
        scene.update(0, poses=wp.from_numpy(T_world_box, dtype=wp.mat44, device=device))
        T_world_target = np.asarray((*target.position, *target.wxyz), dtype=np.float32)
        if target_changed.is_set():
            target_changed.clear()
            seed = robot.state(q=wp.array(cur_q[None], dtype=wp.float32, device=device))
            target_q = planner.ik.solve_numpy(T_world_target, init_state=seed, rest_state=seed).q.numpy()[0]

        # --- solve ---
        res = planner.solve_numpy(cur_q, T_world_target=T_world_target, target_q=target_q, state=state)
        cur_q = res.q_traj[0, 1].copy()

        # --- viewer: show the executed config ---
        with server.atomic():
            timing.value = 0.99 * timing.value + 0.01 * (time.perf_counter() - t0) * 1e3
            urdf_vis.update_cfg(cur_q)
        time.sleep(max(0.0, planner.config.dt - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
