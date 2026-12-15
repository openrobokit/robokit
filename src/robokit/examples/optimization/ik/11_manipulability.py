"""Manipulability-aware IK example: slide the ManipulabilityCost weight live, no solver rebuild."""

import copy

import numpy as np
import viser
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from viser.extras import ViserUrdf

from robokit.costs.dense.manipulability_cost import ManipulabilityCost
from robokit.helpers.ik import IKContext, IKSolver, presets
from robokit.robo import Robot


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"
    urdf = load_robot_description("panda_description")

    # --- IK ---
    robot = Robot.load(urdf)
    link_idx = robot.spec.link_names.index("panda_hand")
    manip_task = ManipulabilityCost(frame_index=IKContext.TARGET_LINK, weight=0.01)
    config = copy.deepcopy(presets.smooth).add(manip_task)
    ik = IKSolver(config, robot=robot, target_links="panda_hand", device=device)
    ik.warmup(batch_size=1)
    init_state = robot.forward_kinematics(
        robot.state(q=wp.from_numpy(robot.spec.midrange_q[None], dtype=wp.float32, device=device))
    )
    T_world_target, state = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0]), init_state  # the gizmo's start
    for _ in range(2):  # the viewer's first two frames: the smoothness term takes each solve part of the way
        state = ik.solve_numpy(T_world_target, prev_state=state, init_state=state)
    m = ik.compute_metrics_numpy(state, T_world_target, 1e-3, 0.01)
    assert m.success[0], f"IK error {m.position_error_m.max():.3g} m, {m.orientation_error_rad.max():.3g} rad"

    # --- viewer ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)
    urdf_vis = ViserUrdf(server, urdf)
    urdf_vis.update_cfg(robot.spec.midrange_q)

    ik_target = server.scene.add_transform_controls(
        "/ik_target", scale=0.2, position=T_world_target[:3], wxyz=T_world_target[3:]
    )
    weight_slider = server.gui.add_slider("Manipulability weight", min=0.0, max=0.1, step=1e-3, initial_value=0.01)
    weight_slider.on_update(lambda _: ik.set_weight(manip_task.name, weight_slider.value))
    manip_readout = server.gui.add_number("Manipulability", 0.0, step=1e-4, disabled=True)

    prev_state = init_state
    while True:
        # --- IK: one solve per frame ---
        solved = ik.solve_numpy(
            np.concatenate([ik_target.position, ik_target.wxyz]),
            prev_state=prev_state,
            init_state=prev_state,
        )
        prev_state = solved

        # --- viewer: visualize the result + Yoshikawa manipulability sqrt(det(J Jᵀ)), J = v + w x p ---
        urdf_vis.update_cfg(solved.q.numpy()[0])
        state = robot.state(q=solved.q)
        robot.forward_kinematics(state)
        robot.compute_motion_subspace(state)
        Jsp = state.get_link_jacobian(link_idx, reference_frame="spatial").numpy()[0]  # (6, dof)
        p = state.get_T_world_link(link_idx).numpy()[0, :3]
        J = Jsp[:3] + np.cross(Jsp[3:], p[:, None], axisa=0, axisb=0, axisc=0)  # (3, dof)
        manip_readout.value = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


if __name__ == "__main__":
    main()
