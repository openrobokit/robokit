# pyright: reportArgumentType=false
# pyright: reportOperatorIssue=false
"""RoboKit backend for the motion-plan benchmark: pose-goal driver."""

import dataclasses
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import warp as wp
import yourdfpy

from robokit.assets.datasets.robometrics import build_obstacle_scene, update_obstacle_scene
from robokit.assets.robots.arms import franka_panda
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.benchmark_utils import time_ms
from robokit.utils.warp_utils import wp_device_type
from scripts.benchmark.motion_plan.benchmark import MotionPlanMetrics, motion_plan_metrics_from_result


def load_planner(
    device: wp_device_type,
    scene: Optional[WarpScene] = None,
    finger_q: float = 0.04,
    num_candidates: Optional[int] = None,
    preset: str = "pose_lbfgs",
    payload_urdf: Optional[Path] = None,
) -> SegmentMotionPlanner:
    """Load a motion-plan preset (default `pose_lbfgs`) with cuRobo's Panda collision model, as the judge."""
    robot = Robot.load(
        franka_panda.fixed_finger_urdf(finger_q=finger_q),
        load_collision_spheres=True,
        collision_spheres_path=Path(__file__).parent / "curobo_collision_spheres.yaml",
        self_collision_ignore_path=Path(__file__).parent / "curobo_self_collision_ignore.yaml",
    )
    config = eval(preset, vars(presets))  # a preset name, or a builder call such as `build_spline_config()`
    rebuild = {}  # what pose_lbfgs's builder takes: the candidate count, and a payload's torque limits
    if num_candidates is not None and num_candidates != config.stages[0].solver.num_candidates[0]:
        rebuild["num_candidates"] = num_candidates
    if payload_urdf is not None and not config.torque_limits:
        rebuild["torque_limits"] = True
    if rebuild:
        if preset != "pose_lbfgs":
            raise ValueError(f"{list(rebuild)} rebuild pose_lbfgs alone; set them in the preset's builder instead")
        config = presets.build_pose_goal_config(**rebuild)
    if payload_urdf is not None:  # a payload: the robot takes its URDF's inertias, efforts and extra links
        urdf = yourdfpy.URDF.load(str(payload_urdf), load_meshes=False, build_scene_graph=False)
        spec = robot.spec
        for joint in urdf.robot.joints:
            if joint.child not in spec.link_names:
                spec = spec.add_fixed_link(
                    joint.child, joint.parent, np.eye(4) if joint.origin is None else joint.origin
                )
        payload = RobotSpec.parse_urdf(urdf)
        rows = [payload.link_names.index(n) if n in payload.link_names else -1 for n in spec.link_names]  # -1: none
        inertial = {
            key: np.concatenate([getattr(payload, key), np.zeros_like(getattr(payload, key)[:1])])[rows]
            for key in ("link_masses", "link_local_com_positions", "link_inertias")
        }
        efforts = payload.actuated_joint_effort_limits
        robot = Robot(dataclasses.replace(spec, **inertial, actuated_joint_effort_limits=efforts))
    return SegmentMotionPlanner(robot=robot, target_links="panda_hand", config=config, device=str(device), scene=scene)


def plan_one(
    planner: SegmentMotionPlanner,
    problem: dict,
    scene_meshes: List[wp.Mesh],
) -> Tuple[np.ndarray, MotionPlanMetrics]:
    """Solve one problem against the planner's WarpScene; returns (q_traj, metrics); shared by benchmark and gallery."""
    goal_position = np.asarray(problem["goal_pose"]["position_xyz"], dtype=np.float32)
    goal_quaternion_wxyz = np.asarray(problem["goal_pose"]["quaternion_wxyz"], dtype=np.float32)
    start = np.asarray(problem["start"], dtype=np.float32)
    goal = np.concatenate([goal_position, goal_quaternion_wxyz])
    ms, result = time_ms(lambda: planner.solve_numpy(start, T_world_target=goal), iters=1, warmup=0)
    solve_time = float(ms[0]) / 1e3
    m = motion_plan_metrics_from_result(
        result,
        solve_time,
        planner.robot,
        planner.target_link_indices[0],
        goal_position,
        goal_quaternion_wxyz,
        scene_meshes,
        planner.device,
    )
    return result.q_traj[0], m


def benchmark_scene(
    planner: SegmentMotionPlanner,
    scene_problems: List[dict],
    warmup_count: int = 3,
    use_box_collision: bool = True,
    traj_sink: Optional[List[Optional[np.ndarray]]] = None,
) -> List[MotionPlanMetrics]:
    """Pose-goal driver: one planner call per problem; its built-in collision retry runs inside the timed solve."""
    metrics_list: List[MotionPlanMetrics] = []
    valid = [problem for problem in scene_problems if problem.get("collision_buffer_ik", 0) >= 0.0]
    if not valid:
        if traj_sink is not None:
            traj_sink.extend(None for _ in scene_problems)
        return [MotionPlanMetrics(skip=True) for _ in scene_problems]
    initial = valid[0]
    for problem in valid:
        if any(problem["obstacles"].get(kind) for kind in ("cuboid", "cylinder", "mesh")):
            initial = problem
            break
    scene, _ = build_obstacle_scene(initial["obstacles"], planner.device, use_box_collision)
    planner = SegmentMotionPlanner(
        planner.config, planner.robot, planner.target_link_indices, scene=scene, device=str(planner.device)
    )
    warmed = False
    for problem in scene_problems:
        if problem.get("collision_buffer_ik", 0) < 0.0:
            metrics_list.append(MotionPlanMetrics(skip=True))
            if traj_sink is not None:
                traj_sink.append(None)
            continue
        scene_meshes = update_obstacle_scene(scene, problem["obstacles"], planner.device)
        if not warmed:
            for _ in range(warmup_count):
                plan_one(planner, problem, scene_meshes)
            warmed = True
        q_traj, m = plan_one(planner, problem, scene_meshes)
        metrics_list.append(m)
        if traj_sink is not None:
            traj_sink.append(np.asarray(q_traj))
    return metrics_list
