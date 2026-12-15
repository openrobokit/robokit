"""Collision-aware IK example: draggable obstacle + self-collision."""

import copy
import time

import numpy as np
import trimesh
import viser
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from viser.extras import ViserUrdf

from robokit.assets.robots.arms import franka_panda
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.geom import WarpScene
from robokit.helpers.ik import IKSolver, presets
from robokit.robo import Robot


FRANKA_SPHERES = franka_panda.COLLISION_SPHERE_PATH
OBSTACLE_RADIUS = 0.1


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"
    urdf = load_robot_description("panda_description")

    # --- IK ---
    robot = Robot.load(
        urdf,
        load_collision_spheres=True,
        collision_spheres_path=FRANKA_SPHERES,
        self_collision_ignore_path=franka_panda.SPHERE_SELF_COLLISION_IGNORE_PATH,
    )
    # world obstacle: one sphere primitive, posed in place each frame so the cached IK graph stays valid
    identity = wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
    obstacle_scene = WarpScene(1, device).add("sphere", [OBSTACLE_RADIUS], poses=identity)
    config = (
        copy.deepcopy(presets.smooth)
        .add(SceneCollisionCost(robot, scene=obstacle_scene, weight=100.0, margin=0.02))
        .add(SelfCollisionCost(robot, representation="sphere", weight=5.0, margin=0.01))
    )
    ik = IKSolver(config, robot=robot, target_links="panda_hand", device=device)
    ik.warmup(batch_size=1)  # optional
    init_state = robot.forward_kinematics(
        robot.state(q=wp.from_numpy(robot.spec.midrange_q[None], dtype=wp.float32, device=device))
    )
    # one solve at the gizmos' start: the target sits inside the obstacle, the arm must stay out of it
    T_world_obstacle = np.eye(4, dtype=np.float32)
    T_world_obstacle[:3, 3] = (0.45, 0.0, 0.45)
    obstacle_scene.update(0, poses=wp.from_numpy(T_world_obstacle[None], dtype=wp.mat44, device=device))
    T_world_target = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0])
    state = ik.solve_numpy(T_world_target, prev_state=init_state, init_state=init_state)
    centers = robot.transform_collision_spheres(state).collision_sphere_centers_world
    gap = (obstacle_scene.query_sdf(centers, distance_only=True).numpy() - robot.spec.collision_sphere_radii).min()
    assert gap > 0, f"the arm is {-gap:.3g} m inside the obstacle"

    # --- viewer ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2, cell_size=0.1)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")
    urdf_vis.update_cfg(robot.spec.midrange_q)
    target = server.scene.add_transform_controls(
        "/ik_target", scale=0.2, position=T_world_target[:3], wxyz=T_world_target[3:]
    )
    obstacle = server.scene.add_transform_controls("/obstacle", scale=0.2, position=T_world_obstacle[:3, 3])
    sphere_mesh = trimesh.creation.icosphere(subdivisions=2, radius=OBSTACLE_RADIUS)
    server.scene.add_mesh_simple(
        "/obstacle/mesh",
        vertices=np.array(sphere_mesh.vertices, dtype=np.float32),
        faces=np.array(sphere_mesh.faces, dtype=np.uint32),
        color=(220, 80, 80),
        opacity=0.6,
    )
    timing = server.gui.add_number("Elapsed (ms)", 0.001, disabled=True)

    prev_state = init_state
    while True:
        # --- IK: one solve per frame ---
        T_world_obstacle[:3, 3] = obstacle.position
        obstacle_scene.update(0, poses=wp.from_numpy(T_world_obstacle[None], dtype=wp.mat44, device=device))
        t0 = time.time()
        state = ik.solve_numpy(
            np.concatenate([target.position, target.wxyz]), prev_state=prev_state, init_state=prev_state
        )
        timing.value = 0.99 * timing.value + 0.01 * (time.time() - t0) * 1000

        # --- viewer: visualize the result ---
        urdf_vis.update_cfg(state.q.numpy()[0])
        prev_state = state
        time.sleep(0.001)


if __name__ == "__main__":
    main()
