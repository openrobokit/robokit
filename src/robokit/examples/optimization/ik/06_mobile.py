"""Mobile-base IK example: Fetch manipulator with a floating base."""

import copy
import time

import numpy as np
import viser
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from viser.extras import ViserUrdf

from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.ik import IKContext, IKSolver, presets
from robokit.robo import Robot


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"

    urdf = load_robot_description("fetch_description")
    target_link_name = "gripper_link"

    # --- IK ---
    robot = Robot.load(urdf)
    # base_weight damps base motion vs the previous frame
    config = copy.deepcopy(presets.planar_base).add(
        SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.1, base_weight=0.5)
    )
    ik = IKSolver(config, robot=robot, target_links=target_link_name, device=device)
    ik.warmup(batch_size=1)
    T_world_target = np.array([0.6, 0.0, 0.55, 0.0, 0.707, 0.0, -0.707])  # the gizmo's start
    m = ik.compute_metrics_numpy(ik.solve_numpy(T_world_target), T_world_target)
    assert m.success[0], (
        f"IK error {m.position_error_m.max():.3g} m, {m.orientation_error_rad.max():.3g} rad, "
        f"limit margin {m.joint_limit_margin[0]:.3g}"
    )

    # --- viewer ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)
    base_frame = server.scene.add_frame("/base", show_axes=False)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/base")
    urdf_vis.update_cfg(robot.spec.midrange_q)
    ik_target = server.scene.add_transform_controls(
        "/ik_target", scale=0.2, position=T_world_target[:3], wxyz=T_world_target[3:]
    )
    timing_handle = server.gui.add_number("Elapsed (ms)", 0.001, disabled=True)

    state = None
    while True:
        # --- IK: solve ---
        start_time = time.time()
        # warm-start from last solution: enables SmoothnessCost + prev-state hysteresis
        state = ik.solve_numpy(np.concatenate([ik_target.position, ik_target.wxyz]), prev_state=state, init_state=state)
        elapsed_time = (time.time() - start_time) * 1000.0
        timing_handle.value = 0.99 * timing_handle.value + 0.01 * elapsed_time

        # --- viewer: render ---
        base_np = state.T_world_base.numpy()[0]
        with server.atomic():
            urdf_vis.update_cfg(state.q.numpy()[0])
            base_frame.position = base_np[:3]
            base_frame.wxyz = base_np[3:]
        time.sleep(0.001)


if __name__ == "__main__":
    main()
