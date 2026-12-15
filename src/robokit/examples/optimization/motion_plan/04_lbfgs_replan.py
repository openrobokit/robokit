# pyright: reportArgumentType=false
"""Fast L-BFGS replans toward a draggable goal every tick, warm-started from the last plan."""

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

    # --- scene ---
    T_world_box = np.eye(4, dtype=np.float32)[None]
    T_world_box[0, :3, 3] = (0.45, 0.3, 0.45)
    scene = WarpScene(1, device).add(
        "box", np.full((1, 3), 0.06, np.float32), poses=wp.from_numpy(T_world_box, dtype=wp.mat44, device=device)
    )

    # --- planner ---
    robot = Robot.load(urdf, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH)
    cur_q = robot.spec.midrange_q.astype(np.float32)
    planner = SegmentMotionPlanner(
        presets.pose_lbfgs_fast,
        robot,
        "panda_hand",
        scene=scene,
        device=device,
    )

    # --- check: the plan to the initial goal reaches it, clear of the box ---
    T_world_target = np.array([0.45, 0.0, 0.35, 0, 1, 0, 0], np.float32)
    result = planner.solve_numpy(cur_q, T_world_target=T_world_target, state=PlanState())
    m = planner.compute_metrics_numpy(
        result.q_traj,
        T_world_target=T_world_target,
        position_threshold_m=1e-3,
        orientation_threshold_rad=2e-3,
        penetration_threshold_mm=1.0,
    )
    assert m.success.all(), (
        f"goal {m.position_error_m.max():.3g} m, {m.orientation_error_rad.max():.3g} rad; penetration {m.penetration_mm.max():.3g} mm"
    )

    # --- viewer ---
    server = viser.ViserServer()
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")
    urdf_vis.update_cfg(cur_q)
    target = server.scene.add_transform_controls(
        "/target", scale=0.2, position=T_world_target[:3], wxyz=T_world_target[3:]
    )
    obstacle = server.scene.add_transform_controls("/obstacle", scale=0.2, position=(0.45, 0.3, 0.45))
    server.scene.add_mesh_trimesh("/obstacle/mesh", trimesh.creation.box((0.12,) * 3))
    timing = server.gui.add_number("Tick (ms)", 0.001, disabled=True)

    state = PlanState()  # each solve warm-starts the next from the executed motion

    while True:
        t0 = time.perf_counter()

        # --- update scene and target ---
        box_center = np.asarray(obstacle.position, np.float32)
        T_world_box[0, :3, 3] = box_center
        scene.update(0, poses=wp.from_numpy(T_world_box, dtype=wp.mat44, device=device))
        T_world_target = np.asarray((*target.position, *target.wxyz), dtype=np.float32)

        # --- solve ---
        result = planner.solve_numpy(cur_q, T_world_target=T_world_target, state=state)
        cur_q = result.q_traj[0, 1].copy()

        # --- viewer ---
        with server.atomic():
            timing.value = 0.99 * timing.value + 0.01 * (time.perf_counter() - t0) * 1e3
            urdf_vis.update_cfg(cur_q)
        time.sleep(max(0.0, planner.config.dt - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
