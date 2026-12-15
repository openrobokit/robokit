"""HOI contact-retargeting gallery: pick a robot and an OMOMO clip; solve once, then scrub it."""

import copy
import dataclasses
import time
from typing import Dict, Optional, Tuple

import numpy as np
import trimesh
import viser
import warp as wp

from robokit.assets.datasets import omomo
from robokit.assets.robots.humanoids import berkeley_humanoid_lite, fourier_gr3, unitree_g1, unitree_h1_2
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline, LinkMapping, build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.loaders import load_omomo_clip
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction
from robokit.robo import Robot
from robokit.utils.visualize_utils import ViserBatchUrdf
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import quaternion_to_matrix


ROBOTS = {  # `g1_interaction` on each robot's links at SMPL-H's joints, and its height
    "g1": (g1_interaction, unitree_g1.HEIGHT),
    "gr3": (
        dataclasses.replace(
            copy.deepcopy(g1_interaction),
            urdf_path=str(fourier_gr3.URDF_PATH),
            collision_spheres_path=str(fourier_gr3.COLLISION_SPHERE_FULL_BODY_PATH),
            link_mapping={
                "base_link": LinkMapping("Pelvis"),
                "left_thigh_roll_link": LinkMapping("L_Hip"),
                "right_thigh_roll_link": LinkMapping("R_Hip"),
                "left_shank_pitch_link": LinkMapping("L_Knee"),
                "right_shank_pitch_link": LinkMapping("R_Knee"),
                "left_foot_roll_link": LinkMapping("L_Ankle"),
                "right_foot_roll_link": LinkMapping("R_Ankle"),
                "left_upper_arm_roll_link": LinkMapping("L_Shoulder"),
                "right_upper_arm_roll_link": LinkMapping("R_Shoulder"),
                "left_lower_arm_pitch_link": LinkMapping("L_Elbow"),
                "right_lower_arm_pitch_link": LinkMapping("R_Elbow"),
                "left_end_effector_link": LinkMapping("L_Wrist"),
                "right_end_effector_link": LinkMapping("R_Wrist"),
            },
        ),
        fourier_gr3.HEIGHT,
    ),
    "h1_2": (
        dataclasses.replace(
            copy.deepcopy(g1_interaction),
            urdf_path=str(unitree_h1_2.URDF_PATH),
            collision_spheres_path=str(unitree_h1_2.COLLISION_SPHERE_FULL_BODY_PATH),
            link_mapping={
                "pelvis": LinkMapping("Pelvis"),
                "left_hip_roll_link": LinkMapping("L_Hip"),
                "right_hip_roll_link": LinkMapping("R_Hip"),
                "left_knee_link": LinkMapping("L_Knee"),
                "right_knee_link": LinkMapping("R_Knee"),
                "left_ankle_roll_link": LinkMapping("L_Ankle"),
                "right_ankle_roll_link": LinkMapping("R_Ankle"),
                "left_shoulder_roll_link": LinkMapping("L_Shoulder"),
                "right_shoulder_roll_link": LinkMapping("R_Shoulder"),
                "left_elbow_link": LinkMapping("L_Elbow"),
                "right_elbow_link": LinkMapping("R_Elbow"),
                "left_wrist_yaw_link": LinkMapping("L_Wrist"),
                "right_wrist_yaw_link": LinkMapping("R_Wrist"),
            },
        ),
        unitree_h1_2.HEIGHT,
    ),
    "bhl": (
        dataclasses.replace(
            copy.deepcopy(g1_interaction),
            urdf_path=str(berkeley_humanoid_lite.URDF_PATH),
            collision_spheres_path=str(berkeley_humanoid_lite.COLLISION_SPHERE_FULL_BODY_PATH),
            link_mapping={
                "imu_2": LinkMapping("Pelvis"),
                "leg_left_hip_roll": LinkMapping("L_Hip"),
                "leg_right_hip_roll": LinkMapping("R_Hip"),
                "leg_left_knee_pitch": LinkMapping("L_Knee"),
                "leg_right_knee_pitch": LinkMapping("R_Knee"),
                "leg_left_ankle_roll": LinkMapping("L_Ankle"),
                "leg_right_ankle_roll": LinkMapping("R_Ankle"),
                "arm_left_shoulder_roll": LinkMapping("L_Shoulder"),
                "arm_right_shoulder_roll": LinkMapping("R_Shoulder"),
                "arm_left_elbow_pitch": LinkMapping("L_Elbow"),
                "arm_right_elbow_pitch": LinkMapping("R_Elbow"),
                "arm_left_hand_link": LinkMapping("L_Wrist"),
                "arm_right_hand_link": LinkMapping("R_Wrist"),
            },
        ),
        berkeley_humanoid_lite.HEIGHT,
    ),
}
FPS = 30.0


def main():
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    clips = omomo.intermimic_names()  # listed from its index; each clip downloads only when selected

    # --- viewer: source panel + playback controls (solves are cached per selection) ---
    server = viser.ViserServer()
    with server.gui.add_folder("Source"):
        robot_dd = server.gui.add_dropdown("Robot", tuple(ROBOTS), initial_value="g1")
        clip_dd = server.gui.add_dropdown("Clip", tuple(clips), initial_value=clips[0])
    frame_slider = server.gui.add_slider("frame", min=0, max=1, step=1, initial_value=0)
    playing = server.gui.add_checkbox("play", True)
    status = server.gui.add_text("status", initial_value="solving...", disabled=True)

    dirty = [True]

    def mark_dirty(_) -> None:
        dirty[0] = True

    robot_dd.on_update(mark_dirty)
    clip_dd.on_update(mark_dirty)

    server.scene.add_grid("/ground", width=6, height=6)
    box_handle: Optional[viser.GlbHandle] = None

    robots: Dict[str, Robot] = {}
    solved: Dict[Tuple[str, str], np.ndarray] = {}
    robot_viz: Optional[ViserBatchUrdf] = None
    qpos = np.zeros((1, 43), dtype=np.float32)
    ndof = 29
    built = ("", "")
    built_obj = ""
    while True:
        if dirty[0]:
            # Snapshot the dropdowns ONCE (callbacks fire on GUI worker threads at any time).
            dirty[0] = False
            selection = (robot_dd.value, clip_dd.value)
            if selection != built:
                robot_name, clip_name = selection
                config, robot_height = ROBOTS[robot_name]
                if robot_name not in robots:
                    robots[robot_name] = config.load_robot(load_meshes=True)
                robot = robots[robot_name]
                obj = clip_name.split("_")[1]
                box_path = str(omomo.mesh_path(obj))

                # --- retargeting: interaction-mesh solve over the whole clip, cached per selection ---
                if selection not in solved:
                    status.value = f"solving {clip_name} on {robot_name}... (~20 s on GPU)"
                    print(f"retargeting {clip_name} -> {robot_name}...")
                    T_world_human, T_world_object_vec7, _, interaction_scale = load_omomo_clip(
                        str(omomo.clip_path(clip_name)),
                        str(omomo.height_dict_path()),
                        clip_name.split("_", maxsplit=1)[0],
                        config.human_joint_names,
                        robot_height=robot_height,
                    )
                    box = trimesh.load(box_path, force="mesh")
                    assert isinstance(box, trimesh.Trimesh)
                    box.apply_scale(interaction_scale)
                    interaction_points, _ = trimesh.sample.sample_surface_even(box, 100, seed=42)
                    T_world_object = np.tile(np.eye(4, dtype=np.float32), (len(T_world_object_vec7), 1, 1))
                    T_world_object[:, :3, :3] = quaternion_to_matrix(T_world_object_vec7[:, 3:])
                    T_world_object[:, :3, 3] = T_world_object_vec7[:, :3]
                    identity = wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
                    scene = WarpScene(1, device).add("mesh", [box], poses=identity).add("plane")
                    retargeter = HumanoidRetargeterOnline(config, robot=robot, scene=scene, device=device)
                    key_indices = [
                        retargeter.human_joint_names.index(entry.human_joint) for entry in config.link_mapping.values()
                    ]
                    scene.update(0, poses=wp.from_numpy(T_world_object[:1], dtype=wp.mat44, device=device))
                    retargeter.interaction_task.set_frame(
                        *build_interaction_mesh_frame(
                            T_world_human[0, key_indices, :3], interaction_points, T_world_object_vec7[0]
                        )
                    )
                    retargeter.warmup(1)
                    root = T_world_human[0, retargeter.human_joint_names.index(config.human_root_name), :3]
                    yaw = np.arctan2(T_world_object_vec7[0, 1] - root[1], T_world_object_vec7[0, 0] - root[0])
                    T_world_base = np.array([*root, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
                    retargeter.reset(wp.from_numpy(T_world_base[None], dtype=wp_vec7, device=device))
                    t0 = time.time()
                    qpos = []
                    for i in range(len(T_world_human)):
                        scene.update(0, poses=wp.from_numpy(T_world_object[i : i + 1], dtype=wp.mat44, device=device))
                        retargeter.interaction_task.set_frame(
                            *build_interaction_mesh_frame(
                                T_world_human[i, key_indices, :3], interaction_points, T_world_object_vec7[i]
                            )
                        )
                        qpos.append(retargeter.solve_numpy(T_world_human[i : i + 1])[0])
                    solved[selection] = np.concatenate([np.stack(qpos), T_world_object_vec7], axis=1)
                    print(f"solved {solved[selection].shape[0]} frames in {time.time() - t0:.1f}s")
                qpos = solved[selection]
                ndof = robot.spec.num_actuated_joints

                # --- viewer: swap in the selected robot and object ---
                if robot_viz is not None:
                    robot_viz.remove()
                robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
                if obj != built_obj:
                    box = trimesh.load(box_path, force="mesh")
                    assert isinstance(box, trimesh.Trimesh)
                    box.apply_scale(interaction_scale)
                    box_handle = server.scene.add_mesh_trimesh("/object", box)
                    built_obj = obj
                frame_slider.value = 0
                frame_slider.max = qpos.shape[0] - 1
                status.value = f"{clip_name} on {robot_name}: {qpos.shape[0]} frames"
                built = selection

        # --- viewer: playback (box pose lives in qpos[:, -7:]) ---
        idx = min(frame_slider.value, qpos.shape[0] - 1)
        if playing.value:
            idx = (idx + 1) % qpos.shape[0]
            frame_slider.value = idx
        if robot_viz is not None and box_handle is not None:
            with server.atomic():
                robot_viz.update_cfg(qpos[idx : idx + 1, 7 : 7 + ndof], T_world_base=qpos[idx : idx + 1, :7])
                box_handle.position = qpos[idx, 7 + ndof : 7 + ndof + 3]
                box_handle.wxyz = qpos[idx, 7 + ndof + 3 : 7 + ndof + 7]
        time.sleep(1.0 / FPS)


if __name__ == "__main__":
    main()
