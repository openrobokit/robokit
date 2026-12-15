# /// script
# dependencies = [
#   "robokit[pt-cu126]",
#   "warp-lang==1.13.0",
#   "robometrics @ git+https://github.com/fishbotics/robometrics.git",
#   "trimesh",
#   "tabulate",
#   "tyro",
#   "tqdm",
#   "robot_descriptions",
#   "yourdfpy",
#   "scipy",
#   "pin",
#   "nvidia-curobo==0.7.8+pt2.9.1cu126",
#   "torch==2.9.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [[tool.uv.index]]
# name = "torch-packages-builder"
# url = "https://jianglongye.github.io/torch_packages_builder"
# explicit = true
#
# [tool.uv.sources]
# robokit = { path = "../../..", editable = true }
# torch = { index = "pytorch-cu126" }
# nvidia-curobo = { index = "torch-packages-builder" }
# ///
"""Benchmark RoboKit against cuRobo motion planning on robometrics, judging both with cuRobo's own success test.

Usage:
    uv run scripts/benchmark/motion_plan/benchmark.py --config robokit-primitive --gpu 0
    uv run scripts/benchmark/motion_plan/benchmark.py            # all configs, serial
"""

import hashlib
import importlib.metadata
import json
import os
import socket
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tyro
import warp as wp


sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from robokit.assets import RUNS_DIR
from robokit.assets.datasets.robometrics import obstacles_to_warp_meshes
from robokit.assets.robots.arms import franka_panda
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import MotionPlanEvaluator, MotionPlanResult
from robokit.helpers.motion_plan import MotionPlanMetrics as LibMotionPlanMetrics
from robokit.robo import Robot
from robokit.utils.benchmark_utils import run_info, write_csv
from robokit.utils.warp_utils import wp_device_type, wp_vec7


wp.config.quiet = True
wp.config.verify_cuda = False

np.random.seed(2)  # noqa: NPY002  (third-party code draws from NumPy's global state)

RESULTS_DIR = Path(__file__).parent


RUN_SHARD_DIR = RUNS_DIR / "benchmark/motion_plan"  # per-run judged rows and plans; also shards runs across GPUs


# --- robot loading ----------------------------------------------------------
def load_collision_robot() -> Robot:
    """Load a Panda Robot with collision spheres for post-hoc collision evaluation."""
    return Robot.load(
        franka_panda.fixed_finger_urdf(),
        load_collision_spheres=True,
        collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH,
    )


# --- penetration + metrics --------------------------------------------------
def evaluate_q_traj(
    q_traj: np.ndarray,
    robot: Robot,
    ee_link_index: int,
    scene_meshes: List[wp.Mesh],
    device: wp_device_type,
    goal7: Optional[np.ndarray] = None,
    goal_q: Optional[np.ndarray] = None,
    pos_tol: float = 0.005,
    ori_tol: float = 0.05,
) -> LibMotionPlanMetrics:
    """Score one trajectory with the library evaluator: reach, penetration (mm), and combined success."""
    scene = WarpScene(1, device)
    if scene_meshes:
        scene.add("mesh", scene_meshes)
    evaluator = MotionPlanEvaluator(robot, ee_link_index, q_traj.shape[0], device=str(device), scene=scene)
    return evaluator.compute_metrics(
        robot.state(q=wp.from_numpy(q_traj[None].astype(np.float32), dtype=wp.float32, device=device)),
        T_world_target=None
        if goal7 is None
        else wp.from_numpy(goal7[None].astype(np.float32), dtype=wp_vec7, device=device),
        target_q=None
        if goal_q is None
        else wp.from_numpy(goal_q[None].astype(np.float32), dtype=wp.float32, device=device),
        position_threshold_m=pos_tol,
        orientation_threshold_rad=ori_tol,
    )


def _penetration_mm(
    q_traj: np.ndarray,
    robot: Robot,
    ee_link_index: int,
    scene_meshes: List[wp.Mesh],
    device: wp_device_type,
    include_endpoints: bool = False,
) -> float:
    """Deepest penetration of one trajectory, in mm; the given start and goal frames are skipped by default."""
    if not scene_meshes:
        return 0.0
    frames = evaluate_q_traj(q_traj, robot, ee_link_index, scene_meshes, device).penetration_mm.numpy()[0]
    return float(np.max(frames if include_endpoints else frames[1:-1], initial=0.0))


@dataclass
class MotionPlanMetrics:
    """Metrics for a single trajectory optimization problem."""

    success: bool = False
    native_success: Optional[bool] = None  # cuRobo's own success flag, when captured by its runner
    skip: bool = False
    total_time: float = 0.0
    native_time: Optional[float] = None  # cuRobo result.total_time, when captured by its runner
    position_error: float = float("inf")
    orientation_error: float = float("inf")
    cspace_path_length: float = 0.0
    max_jerk: float = 0.0
    motion_time: float = 0.0
    num_frames: int = 0
    max_penetration_mm: float = 0.0
    frame_time: Union[float, List[float]] = 0.0  # the frames' uniform step, or each frame's time (s)


def frame_times(q: np.ndarray, time: Union[float, List[float], np.ndarray]) -> np.ndarray:
    """Each frame's time (s): `time` itself, or a uniform step's multiples."""
    if np.ndim(time) == 0 and not (np.isfinite(time) and float(time) > 0):
        raise ValueError("Trajectory dt must be positive and finite.")
    return np.arange(len(q)) * float(time) if np.ndim(time) == 0 else np.asarray(time, np.float64)


def trajectory_derivatives(
    q: np.ndarray, time: Union[float, List[float], np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint velocity, acceleration and jerk of the quartic through each frame and two neighbors a side, ends held.

    >>> v, a, j = trajectory_derivatives(np.zeros((5, 2)), 0.1)
    >>> float(np.abs(v).max() + np.abs(a).max() + np.abs(j).max())
    0.0
    >>> q = np.array([0.0, 0.5, 2.0, 4.5, 8.0])[:, None]  # 4 t^2 at these times
    >>> v, a, _ = trajectory_derivatives(q, [0.0, 0.25 * 2**0.5, 0.5 * 2**0.5, 0.75 * 2**0.5, 2**0.5])
    >>> round(float(v[2, 0]) / 0.5**0.5, 6), round(float(a[2, 0]), 6)  # 8 t and 8 at t = 0.5**0.5
    (8.0, 8.0)
    """
    t = frame_times(q, time)
    if len(t) > 1 and not (np.isfinite(t).all() and (np.diff(t) > 0).all()):
        raise ValueError("Trajectory times must be finite and strictly increasing.")
    first, last = (t[1] - t[0], t[-1] - t[-2]) if len(t) > 1 else (1.0, 1.0)
    p = np.pad(np.asarray(q, np.float64), ((2, 2), (0, 0)), mode="edge")
    t = np.concatenate([t[0] - np.array([2 * first, first]), t, t[-1] + np.array([last, 2 * last])])
    window = np.stack([t[k : k + len(q)] for k in range(5)], 1) - t[2 : 2 + len(q), None]  # (frames, 5)
    rows = np.stack([p[k : k + len(q)] for k in range(5)], 1) - p[2 : 2 + len(q), None]  # (frames, 5, dofs)
    coefficients = np.linalg.solve(np.vander(window.reshape(-1), 5, increasing=True).reshape(-1, 5, 5), rows)
    return coefficients[:, 1], 2.0 * coefficients[:, 2], 6.0 * coefficients[:, 3]


def motion_plan_metrics_from_q_traj(
    q_traj: np.ndarray,
    goal_position: np.ndarray,
    goal_wxyz: np.ndarray,
    time: Union[float, List[float], np.ndarray],
    solve_time: float,
    robot: Robot,
    ee_link_index: int,
    scene_meshes: List[wp.Mesh],
    device: wp_device_type,
    include_last: bool = False,
    pos_tol: float = 0.005,
    ori_tol: float = 0.05,
) -> MotionPlanMetrics:
    """MotionPlanMetrics of a joint trajectory at `time` (a step or frame times); include_last judges its last frame."""
    scored = evaluate_q_traj(
        q_traj,
        robot,
        ee_link_index,
        scene_meshes,
        device,
        goal7=np.concatenate([goal_position, goal_wxyz]),
        pos_tol=pos_tol,
        ori_tol=ori_tol,
    )

    diffs = np.diff(q_traj, axis=0)
    path_length = float(np.sum(np.linalg.norm(diffs, axis=-1)))
    moving = np.flatnonzero(np.linalg.norm(diffs, axis=-1) > 1.0e-6)  # cuRobo pads still frames at both ends
    times = frame_times(q_traj, time)
    _, _, jerk = trajectory_derivatives(q_traj, times)

    return MotionPlanMetrics(
        success=bool(scored.success.numpy()[0]),
        total_time=solve_time,
        position_error=float(scored.position_error_m.numpy()[0]) * 1000.0,
        orientation_error=float(scored.orientation_error_rad.numpy()[0]),
        cspace_path_length=path_length,
        max_jerk=float(np.max(np.abs(jerk))) if jerk.size > 0 else 0.0,
        motion_time=float(times[moving[-1] + 1] - times[moving[0]]) if moving.size else 0.0,
        num_frames=q_traj.shape[0],
        frame_time=time if np.ndim(time) == 0 else times.tolist(),
        max_penetration_mm=float(
            np.max(
                scored.penetration_mm.numpy()[0, 1:] if include_last else scored.penetration_mm.numpy()[0, 1:-1],
                initial=0.0,
            )
        ),
    )


def motion_plan_metrics_from_robot_q_traj(
    q_traj: np.ndarray,
    robot: Robot,
    ee_link_index: int,
    goal_position: np.ndarray,
    goal_wxyz: np.ndarray,
    time: Union[float, List[float], np.ndarray],
    solve_time: float,
    scene_meshes: List[wp.Mesh],
    device: wp_device_type,
    include_last: bool = False,
) -> MotionPlanMetrics:
    return motion_plan_metrics_from_q_traj(
        q_traj=q_traj,
        goal_position=goal_position,
        goal_wxyz=goal_wxyz,
        time=time,
        solve_time=solve_time,
        robot=robot,
        ee_link_index=ee_link_index,
        scene_meshes=scene_meshes,
        device=device,
        include_last=include_last,
    )


def motion_plan_metrics_from_result(
    result: MotionPlanResult[np.ndarray],
    solve_time: float,
    robot: Robot,
    ee_link_index: int,
    goal_position: np.ndarray,
    goal_wxyz: np.ndarray,
    scene_meshes: List[wp.Mesh],
    device: wp_device_type,
    batch_index: int = 0,
) -> MotionPlanMetrics:
    return motion_plan_metrics_from_robot_q_traj(
        q_traj=result.q_traj[batch_index],
        robot=robot,
        ee_link_index=ee_link_index,
        goal_position=goal_position,
        goal_wxyz=goal_wxyz,
        time=result.time_traj[batch_index],
        solve_time=solve_time,
        scene_meshes=scene_meshes,
        device=device,
    )


# --- neutral judge (cuRobo FK + spheres for every method) -------------------
def load_judge_robot(mpinets: bool):
    """Use cuRobo's franka kinematics and self-collision from franka.yml and spheres/franka_mesh.yml, buffer 0."""
    from curobo.util_file import get_robot_configs_path, join_path, load_yaml
    from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig

    robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
    robot_cfg["kinematics"]["collision_sphere_buffer"] = 0.0
    robot_cfg["kinematics"]["collision_spheres"] = "spheres/franka_mesh.yml"
    robot_cfg["kinematics"]["collision_link_names"].remove("attached_object")
    robot_cfg["kinematics"]["ee_link"] = "panda_hand"
    if mpinets:
        robot_cfg["kinematics"]["lock_joints"] = {"panda_finger_joint1": 0.025, "panda_finger_joint2": 0.025}
    return RobotWorld(RobotWorldConfig.load_from_config(robot_cfg, collision_activation_distance=0.0))


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _problem_obbs(obstacles: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stacked (t [B,3], R [B,3,3], half [B,3]) of cuRobo's own OBB world (`WorldConfig.get_obb_world`)."""
    from curobo.geom.types import WorldConfig

    cuboids = WorldConfig.from_dict(obstacles).get_obb_world().cuboid
    poses = np.asarray([c.pose for c in cuboids], dtype=np.float64).reshape(-1, 7)
    rotations = np.asarray([_quat_to_rot(pose[3:7]) for pose in poses]).reshape(-1, 3, 3)
    return poses[:, :3], rotations, np.asarray([c.dims for c in cuboids], dtype=np.float64).reshape(-1, 3) / 2.0


_JUDGE_GEOMETRY: Dict[
    int, tuple
] = {}  # id(obstacles) -> (obstacles, obbs, mesh scene); holding obstacles keeps ids unique


def judge_trajectory(
    judge: object,
    q_traj: np.ndarray,
    obstacles: dict,
    device: str,
    goal7: Optional[np.ndarray] = None,
    time: Optional[Union[float, List[float]]] = None,
    dynamics: Optional[Tuple[object, object]] = None,
) -> dict:
    """cuRobo's collision, limit and goal checks (`time`: a step or frame times, every 25 ms; `dynamics`: effort)."""
    import torch

    q = torch.from_numpy(q_traj.astype(np.float32)).to(device)
    limits = judge.kinematics.get_joint_limits()
    dynamics_ok = True
    if time is not None and (np.ndim(time) > 0 or time):
        held = q_traj.astype(np.float64)
        times = frame_times(held, time)
        vel, acc, jerk = trajectory_derivatives(held, times)
        # the states linear in time every 25 ms or a little less, evenly to the last frame, as the planner checks
        grid = np.linspace(0.0, times[-1], int(np.ceil(times[-1] / 0.025)) + 1)
        dense = [
            np.stack([np.interp(grid, times, x[:, d]) for d in range(x.shape[1])], 1) for x in (held, vel, acc, jerk)
        ]
        q = torch.from_numpy(dense[0].astype(np.float32)).to(device)
        if dynamics is not None:
            import pinocchio as pin

            model, data = dynamics
            torque = max(
                float(np.max(np.abs(pin.rnea(model, data, *row)) / model.effortLimit)) for row in zip(*dense[:3])
            )
            dynamics_torque_ratio = torque
        dynamics_ok = all(
            bool(((x >= b[0].cpu().numpy()) & (x <= b[1].cpu().numpy())).all())
            for x, b in zip(dense[1:], (limits.velocity, limits.acceleration, limits.jerk))
        ) and (dynamics is None or dynamics_torque_ratio <= 1.0)
    if id(obstacles) not in _JUDGE_GEOMETRY:
        meshes = obstacles_to_warp_meshes(obstacles, device)
        scene = WarpScene(1, device).add("mesh", meshes) if meshes else None
        _JUDGE_GEOMETRY[id(obstacles)] = (obstacles, _problem_obbs(obstacles), scene)
    _, (t, R, half), scene = _JUDGE_GEOMETRY[id(obstacles)]
    state = judge.kinematics.get_state(q)
    lower, upper = limits.position
    out = {
        "self_collision": bool((judge.get_self_collision_distance(state.link_spheres_tensor.unsqueeze(1)) > 0.0).any()),
        "limit_violation_rad": float(torch.clamp(torch.maximum(lower - q, q - upper), min=0.0).max()),
        # curobo_benchmark.py widens the float32 limits in place by 0.2 rad; compare the same way
        "within_curobo_limits": bool(((q >= lower - 0.2) & (q <= upper + 0.2)).all()),
        "dynamics_ok": dynamics_ok,
    }
    if time is not None and (np.ndim(time) > 0 or time):
        out.update(velocity=float(np.abs(vel).mean()), acceleration=float(np.abs(acc).max()))
        if dynamics is not None:
            out["torque_ratio"] = dynamics_torque_ratio
    if goal7 is not None:
        gw, gx, gy, gz = goal7[3:].astype(np.float64)
        cw, cx, cy, cz = state.ee_quaternion[-1].cpu().numpy().astype(np.float64)
        rot = np.array(
            [
                cw * gx - gw * cx + gz * cy - gy * cz,
                cw * gy - gw * cy + gx * cz - gz * cx,
                cw * gz - gw * cz + gy * cx - gx * cy,
            ]
        )
        out["pos_err_mm"] = float(np.linalg.norm(state.ee_position[-1].cpu().numpy() - goal7[:3])) * 1000.0
        out["rot_err"] = float(np.linalg.norm(rot))  # cuRobo's rotation_error: |vector part of goal^-1 * current|
    spheres = state.link_spheres_tensor.reshape(-1, 4)
    spheres = spheres[spheres[:, 3] > 0].cpu().numpy()
    centers, radii = spheres[:, :3], spheres[:, 3]
    d = np.abs(np.einsum("bsi,bij->bsj", centers[None] - t[:, None], R)) - half[:, None]
    signed = np.linalg.norm(np.clip(d, 0.0, None), axis=-1) + np.clip(d.max(axis=-1), None, 0.0)
    out["obb_mm"] = float(np.max(radii - signed, initial=0.0)) * 1000.0
    out["mesh_mm"] = 0.0
    if scene is not None:
        c_wp = wp.from_numpy(centers.astype(np.float32), dtype=wp.vec3, device=device)
        scene_indices = wp.zeros(len(centers), dtype=wp.int32, device=device)
        sdf = scene.query_sdf(c_wp, scene_indices=scene_indices, distance_only=True)
        out["mesh_mm"] = max(0.0, float(-(sdf.numpy() - radii).min()) * 1000.0)
    return out


# --- configs ----------------------------------------------------------------
# A config may add a "plugin" module (`prepare`, `solve`, `score`, `finish`) for variants kept outside this file.
CONFIGS = {
    "robokit-primitive": {"backend": "robokit"},
    "curobo-primitive": {"backend": "curobo"},
    # cuRobo >= 0.9 C++ runtime plans saved by its cpp_runtime/benchmarks/run_benchmarks.py in --native-dir
    "curobo-native-0kg": {"backend": "curobo_native", "payload": "0kg"},
    "curobo-native-3kg": {"backend": "curobo_native", "payload": "3kg"},
}


@dataclass(frozen=True)
class ResultsCsv:
    """The results csv: its file name and columns."""

    name: str = "results.csv"
    # (csv column, aggregate key, format); every column gets a _std twin across runs
    metrics: List[Tuple[str, str, str]] = field(
        default_factory=lambda: [
            ("reach_percent", "reach", ".2f"),
            (
                "success_percent",
                "sr",
                ".2f",
            ),  # cuRobo's success test: reached, no frame in world / self collision, limits +0.2 rad
            ("success_strict_percent", "sr_strict", ".2f"),  # same, with zero joint-limit tolerance
            ("time_mean_s", "time_mean", ".4f"),
            ("time_p98_s", "time_p98", ".4f"),
            ("motion_s", "motion", ".3f"),
            ("path_rad", "path", ".3f"),
            ("jerk", "jerk", ".1f"),
        ]
    )
    statistics: Tuple[str, ...] = ("mean", "case_std", "median", "p75", "p95", "p98")
    distributions: List[Tuple[str, str, str]] = field(
        default_factory=lambda: [
            ("time", "s", ".4f"),
            ("time_success", "s", ".4f"),
            ("time_native", "s", ".4f"),
            ("motion", "s", ".3f"),
            ("path", "rad", ".3f"),
            ("jerk", "", ".1f"),
            ("velocity", "rad_s", ".3f"),
            ("acceleration", "rad_s2", ".3f"),
            ("position_error", "mm", ".4f"),
            ("rotation_error", "", ".6f"),
            ("jerk_rms", "rad_s3", ".3f"),
        ]
    )
    headers: List[str] = field(default_factory=lambda: ["config", "split", "runs", "n"])


RESULTS_CSV = ResultsCsv()
for metric, unit, fmt in RESULTS_CSV.distributions:
    for statistic in RESULTS_CSV.statistics:
        key = metric if statistic == "mean" and not metric.startswith("time") else f"{metric}_{statistic}"
        if key not in {key for _, key, _ in RESULTS_CSV.metrics}:
            RESULTS_CSV.metrics.append((f"{metric}_{statistic}_{unit}".rstrip("_"), key, fmt))
RESULTS_CSV.headers.extend(c + s for c, _, _ in RESULTS_CSV.metrics for s in ("", "_std", "_ci95"))


@dataclass
class Config:
    config: str = ""  # one of CONFIGS; empty = all, serial (curobo-native-* only with --native-dir)
    gpu: int = 0
    runs: int = 5
    warmup_count: int = 3
    curobo_trajopt_candidates: int = 4
    curobo_num_timesteps: int = 32  # cuRobo's own trajopt horizon
    run_id: int = (
        -1
    )  # >=0: execute ONE run, shard to ~/.robokit/runs/benchmark/motion_plan/, aggregate when all --runs shards exist
    sample_per_split: int = 0  # 100 gives a fixed 200-case screening set; 0 keeps the full datasets
    seed: int = 2
    output_dir: Optional[Path] = None  # isolate each experiment, including its raw rows
    aggregate_only: bool = False  # recompute CSV from saved runs on CPU; no planners or datasets loaded
    preset: str = "pose_lbfgs"  # robokit configs: the motion_plan preset to plan with
    payload_urdf_dir: Optional[Path] = None  # judge joint torques with cuRobo's exported payload URDFs found here
    native_dir: Optional[Path] = None  # curobo-native-*: the output directory of cuRobo's run_benchmarks.py


def load_datasets(sample_per_split: int = 0) -> List[Tuple[str, dict]]:
    """Load eligible cases, optionally sampling fixed scene-balanced subsets without changing case identities."""
    import yaml
    from robometrics.file_structure import get_dataset_path

    files = [("motion_benchmaker", "mb_set.yaml"), ("mpinets", "mpinets_set.yaml")]
    datasets = [
        (
            name,
            yaml.load((get_dataset_path() / filename).read_text(), Loader=yaml.CSafeLoader),
        )
        for name, filename in files
    ]
    rng = np.random.default_rng(0)
    for split, scenes in datasets:
        for scene, problems in scenes.items():
            scenes[scene] = [
                dict(p, case=f"{split}/{scene}/{i}")
                for i, p in enumerate(problems)
                if p.get("collision_buffer_ik", 0) >= 0.0
            ]
        if sample_per_split:
            # Round-robin scene categories so small, difficult categories stay represented.
            shuffled = [rng.permutation(len(problems)).tolist() for problems in scenes.values()]
            selected = {scene: set() for scene in scenes}
            for _ in range(sample_per_split):
                for keep, indices in zip(selected.values(), shuffled):
                    if indices and sum(map(len, selected.values())) < sample_per_split:
                        keep.add(indices.pop())
            for scene, keep in selected.items():
                scenes[scene] = [p for i, p in enumerate(scenes[scene]) if i in keep]
    return datasets


def run_config_once(cfg: Config, name: str, datasets: List[Tuple[str, dict]]) -> List[dict]:
    """One pass of a config; returns per-problem rows of reach/success/time, skipped ones omitted."""
    spec = CONFIGS[name]
    plugin = spec.get("plugin")
    device = wp.get_device(f"cuda:{cfg.gpu}")
    rows: List[dict] = []
    for dataset_name, problems in datasets:
        mpinets = "dresser_task_oriented" in problems
        flat = [p for sp in problems.values() for p in sp if p.get("collision_buffer_ik", 0) >= 0.0]
        if not flat:
            continue
        trajs: List[Optional[np.ndarray]] = []
        metrics: List[MotionPlanMetrics] = []
        extras = [{} for _ in flat]
        if spec["backend"] == "robokit":
            from scripts.benchmark.motion_plan import robokit_motion_plan as rk

            finger_q = 0.025 if mpinets else 0.04
            urdf = None if cfg.payload_urdf_dir is None else cfg.payload_urdf_dir / f"dynamics_{dataset_name}_1.urdf"
            planner = rk.load_planner(device=device, finger_q=finger_q, preset=cfg.preset, payload_urdf=urdf)
            if plugin is not None:
                metrics, trajs, extras = plugin.solve(planner, flat, spec, cfg)
            else:
                metrics = rk.benchmark_scene(
                    planner, flat, warmup_count=cfg.warmup_count, use_box_collision=True, traj_sink=trajs
                )
        elif spec["backend"] == "curobo_native":  # judge saved native plans: positions at their uniform dt
            assert cfg.native_dir is not None, "curobo-native-* needs --native-dir"
            stem = cfg.native_dir / f"{dataset_name}_{spec['payload']}.jsonl"
            states = np.fromfile(f"{stem}.states.f32", dtype=np.float32)
            identities = json.loads((cfg.native_dir / f"{dataset_name}_problems.json").read_text())
            native = {}
            for line in stem.read_text().splitlines():
                record = json.loads(line)
                identity = identities[record["index"]]
                native[f"{dataset_name}/{identity['scene']}/{identity['problem']}"] = record
            for p in flat:
                record = native.get(p["case"])
                if record is None:  # not planned by this (possibly partial) native run
                    metrics.append(MotionPlanMetrics(skip=True))
                    trajs.append(None)
                    continue
                m = MotionPlanMetrics(total_time=record["plan_time_s"], native_time=record["plan_time_s"])
                m.native_success = bool(record["success"])
                q = None
                if record["success"]:
                    steps, dof = record["steps"], 7
                    q = states[record["state_offset"] : record["state_offset"] + steps * dof].reshape(steps, dof)
                    q = q.astype(np.float64)
                    diffs = np.linalg.norm(np.diff(q, axis=0), axis=-1)
                    moving = np.flatnonzero(diffs > 1.0e-6)
                    m.frame_time = record["dt"]
                    m.motion_time = ((moving[-1] + 1 - moving[0]) if moving.size else 0) * m.frame_time
                    m.cspace_path_length = float(diffs.sum())
                    m.max_jerk = float(np.abs(trajectory_derivatives(q, m.frame_time)[2]).max())
                metrics.append(m)
                trajs.append(q)
        else:
            from scripts.benchmark.motion_plan import curobo_motion_plan as cu

            metrics = []
            for scene_name, scene_problems in problems.items():
                scene_problems = [p for p in scene_problems if p.get("collision_buffer_ik", 0) >= 0.0]
                if not scene_problems:
                    continue
                metrics += cu.benchmark_scene(
                    scene_problems,
                    scene_name=scene_name,
                    tsteps=cfg.curobo_num_timesteps,
                    trajopt_candidates=cfg.curobo_trajopt_candidates,
                    mpinets=mpinets,
                    warmup_count=cfg.warmup_count,
                    traj_sink=trajs,
                )

        judge = load_judge_robot(mpinets)
        dynamics = None
        if cfg.payload_urdf_dir is not None:  # cuRobo's 3 kg benchmark model: payload at the hand, URDF effort limits
            import pinocchio as pin

            model = pin.buildModelFromUrdf(str(cfg.payload_urdf_dir / f"dynamics_{dataset_name}_1.urdf"))
            dynamics = (model, model.createData())
        judge_device = "cuda:0" if str(device).startswith("cuda") else str(device)
        assert len(metrics) == len(flat), (len(metrics), len(flat))
        assert len(trajs) == len(flat), (len(trajs), len(flat))
        assert len(extras) == len(flat), (len(extras), len(flat))
        for p, m, tr, extra in zip(flat, metrics, trajs, extras):
            if m.skip or tr is None:
                if not m.skip:
                    fail = {
                        "reach": False,
                        "success": False,
                        "success_strict": False,
                        "time": m.total_time,
                        "native_time": m.native_time,
                        "native_success": m.native_success,
                    }
                    rows.append({"split": dataset_name, "case": p["case"], **fail, **extra})
                continue
            goal7 = np.concatenate([p["goal_pose"]["position_xyz"], p["goal_pose"]["quaternion_wxyz"]])
            j = judge_trajectory(judge, np.asarray(tr), p["obstacles"], judge_device, goal7, m.frame_time, dynamics)
            reach = j["pos_err_mm"] <= 5.0 and j["rot_err"] <= 0.05  # the judge's position / rotation thresholds
            world_mm = j["obb_mm"]
            _, _, jerk = trajectory_derivatives(np.asarray(tr, dtype=np.float64), m.frame_time)
            extra["jerk_rms"] = float(np.sqrt(np.mean(jerk**2)))
            feasible = reach and world_mm <= 0.0 and not j["self_collision"] and j["dynamics_ok"]
            if plugin is not None:
                feasible = plugin.score(extra, np.asarray(tr), jerk) and feasible
            rows.append(
                {
                    "split": dataset_name,
                    "case": p["case"],
                    "judge": j,
                    "reach": bool(reach),
                    # curobo_benchmark.py widens the URDF joint limits by 0.2 rad; strict allows none
                    "success": bool(feasible and j["within_curobo_limits"]),
                    "success_strict": bool(feasible and j["limit_violation_rad"] <= 0.0),
                    "time": m.total_time,
                    "native_time": m.native_time,
                    "native_success": m.native_success,
                    "motion": m.motion_time,
                    "path": m.cspace_path_length,
                    "jerk": m.max_jerk,
                    "velocity": j.get("velocity", 0.0),
                    "acceleration": j.get("acceleration", 0.0),
                    "position_error": j["pos_err_mm"],
                    "rotation_error": j["rot_err"],
                    **extra,
                }
            )
            rows[-1].update(q=np.asarray(tr).tolist(), frame_time=m.frame_time)  # the plan itself, for inspect_cases.py
        print(f"  [{name}] {dataset_name}: n={len(flat)}")
    return rows


def summarize(runs: List[List[dict]], split: str) -> dict:
    """Per-run distributions, then their mean, population std and Student-t 95% CI across runs."""
    from scipy.stats import t as student_t

    def rates(rows: List[dict]) -> dict:
        ok = [r for r in rows if r["success"]]  # motion metrics over successes, as curobo_benchmark.py
        for row in ok:
            if "jerk_rms" not in row and "q" in row:
                jerk = trajectory_derivatives(
                    np.asarray(row["q"], dtype=np.float64), row.get("frame_time", row.get("dt"))
                )[2]
                row["jerk_rms"] = float(np.sqrt(np.mean(jerk**2)))
            if "velocity" not in row or "acceleration" not in row:
                velocity, acceleration, _ = trajectory_derivatives(
                    np.asarray(row["q"], dtype=np.float64), row.get("frame_time", row.get("dt"))
                )
                row.update(velocity=float(np.abs(velocity).mean()), acceleration=float(np.abs(acceleration).max()))
            if "position_error" not in row:
                row["position_error"] = row["judge"]["pos_err_mm"]
            if "rotation_error" not in row:
                row["rotation_error"] = row["judge"]["rot_err"]
        data = {
            "reach": float(np.mean([r["reach"] for r in rows])) * 100.0,
            "sr": len(ok) / len(rows) * 100.0,
            "sr_strict": float(np.mean([r["success_strict"] for r in rows])) * 100.0,
        }
        for metric, _, _ in RESULTS_CSV.distributions:
            if metric == "time_native":
                values = [
                    r["native_time"] for r in rows if r.get("native_success") and r.get("native_time") is not None
                ]
            else:
                values = [
                    r.get("time" if metric == "time_success" else metric, np.nan)
                    for r in (rows if metric == "time" else ok)
                ]
            statistics = (
                [np.mean(values), np.std(values), np.median(values), *np.percentile(values, [75, 95, 98])]
                if values
                else [np.nan] * len(RESULTS_CSV.statistics)
            )
            for statistic, value in zip(RESULTS_CSV.statistics, statistics):
                key = metric if statistic == "mean" and not metric.startswith("time") else f"{metric}_{statistic}"
                data[key] = float(value)
        return data

    per_run = [rates([r for r in run if split == "overall" or r["split"] == split]) for run in runs]
    agg = {k: float(np.mean([p[k] for p in per_run])) for k in per_run[0]}
    agg.update({f"{k}_std": float(np.std([p[k] for p in per_run])) for k in per_run[0]})
    ci_scale = float(student_t.ppf(0.975, len(runs) - 1) / np.sqrt(len(runs))) if len(runs) > 1 else float("nan")
    agg.update(
        {
            f"{k}_ci95": float(ci_scale * np.std([p[k] for p in per_run], ddof=1)) if len(runs) > 1 else float("nan")
            for k in per_run[0]
        }
    )
    agg["n"] = len([r for r in runs[0] if split == "overall" or r["split"] == split])
    return agg


def update_results_csv(name: str, cfg: Config, runs: List[List[dict]], saved: Optional[dict] = None) -> dict:
    """Save this config's per-split + overall rows; returns the overall aggregate; `saved`: the runs' saved metadata."""
    splits = [*sorted({r["split"] for run in runs for r in run}), "overall"]
    aggs = {split: summarize(runs, split) for split in splits}
    config = saved["config"] if saved else asdict(cfg)
    keys = ["seed", "warmup_count", "sample_per_split"]
    if CONFIGS[name].get("backend") == "curobo":
        keys += ["curobo_trajopt_candidates", "curobo_num_timesteps"]
    settings = {k: config.get(k, "unknown") for k in keys}
    hardware = {}  # empty: `write_csv` stamps this machine
    if saved:  # where the saved runs ran; older runs saved "gpu=<name>, <uuid> | cpu=... | commit=... | date=..."
        info = saved["hardware"]
        info = dict(part.partition("=")[::2] for part in info.split(" | ")) if isinstance(info, str) else info
        hardware = {k: info.get(k) or "unknown" for k in ("gpu", "cpu", "commit", "date")}
        hardware["gpu"] = hardware["gpu"].split(",")[0]
    rows = []
    for split, agg in aggs.items():
        values = [name, split, len(runs), agg["n"]]
        values += [f"{agg[key + s]:{fmt}}" for _, key, fmt in RESULTS_CSV.metrics for s in ("", "_std", "_ci95")]
        rows.append({**dict(zip(RESULTS_CSV.headers, values)), **settings, **hardware})
    write_csv((cfg.output_dir or RESULTS_DIR) / RESULTS_CSV.name, rows, key=["config", "split"])
    return aggs["overall"]


def run_config(cfg: Config, name: str) -> None:
    """Run all benchmark repetitions in-process, or one per `--run-id` shard and aggregate once all shards exist."""
    if cfg.sample_per_split < 0 or cfg.runs < 1 or cfg.run_id >= cfg.runs:
        raise ValueError("Require sample_per_split >= 0, runs >= 1, and run_id < runs.")
    if cfg.sample_per_split and cfg.output_dir is None:
        raise ValueError("Subset runs require a separate output_dir.")
    plugin = CONFIGS[name].get("plugin")
    shard_dir = cfg.output_dir / "outputs" if cfg.output_dir else RUN_SHARD_DIR
    if not cfg.aggregate_only:
        import torch

        datasets = load_datasets(cfg.sample_per_split)
        if plugin is not None:
            datasets = plugin.prepare(cfg, datasets)
        source_root = Path(__file__).resolve().parents[3]
        source_hash = hashlib.sha256()
        benchmark_files = [p for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".yaml", ".yml", ".json")]
        if plugin is not None:
            benchmark_files += list(Path(plugin.__file__).parent.glob("*.py"))
        for path in sorted((source_root / "src").rglob("*.py")) + sorted(benchmark_files):
            source_hash.update(str(path.relative_to(source_root)).encode())
            source_hash.update(path.read_bytes())
        dataset_hash = hashlib.sha256(json.dumps(datasets, sort_keys=True).encode()).hexdigest()
        shard_dir.mkdir(parents=True, exist_ok=True)
        for run_id in [cfg.run_id] if cfg.run_id >= 0 else range(cfg.runs):
            np.random.seed(cfg.seed + run_id)  # noqa: NPY002  (third-party code draws from NumPy's global state)
            torch.manual_seed(cfg.seed + run_id)
            print(f"=== {name} (run {run_id + 1}/{cfg.runs}) ===", flush=True)
            rows = run_config_once(cfg, name, datasets)
            (shard_dir / f"{name}.run{run_id}.json").write_text(json.dumps(rows))
            metadata = {
                "session": os.environ.get("MOTION_BENCHMARK_SESSION", ""),
                "host": socket.gethostname(),
                "hardware": run_info(),
                "config": asdict(cfg),
                "seed": cfg.seed + run_id,
                "command": sys.argv,
                "source_sha256": source_hash.hexdigest(),
                "dataset_sha256": dataset_hash,
                "versions": {
                    p: importlib.metadata.version(p) for p in ("torch", "warp-lang", "nvidia-curobo", "robometrics")
                },
                "threads": {
                    p: os.environ.get(p) for p in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                },
            }
            (shard_dir / f"{name}.run{run_id}.meta.json").write_text(json.dumps(metadata, default=str, indent=2))
    shards = [shard_dir / f"{name}.run{k}.json" for k in range(cfg.runs)]
    if not all(p.exists() for p in shards):
        if cfg.aggregate_only:
            raise FileNotFoundError(f"Missing saved runs: {[str(p) for p in shards if not p.exists()]}")
        print(f"{name}: shard {cfg.run_id} done ({sum(p.exists() for p in shards)}/{cfg.runs})")
        return
    saved = None
    if cfg.aggregate_only:
        metadatas = [json.loads((shard_dir / f"{name}.run{k}.meta.json").read_text()) for k in range(cfg.runs)]
        for k, meta in enumerate(metadatas):
            if meta["seed"] != cfg.seed + k or any(
                meta["config"][key] != getattr(cfg, key) for key in ("runs", "sample_per_split")
            ):
                raise ValueError("Saved runs do not match the requested seed, runs or sample_per_split.")
        if any(len({meta[key] for meta in metadatas}) != 1 for key in ("source_sha256", "dataset_sha256")):
            raise ValueError("Saved runs have different source or dataset hashes.")
        saved = metadatas[0]
    runs = [json.loads(p.read_text()) for p in shards]
    if any([r["case"] for r in run] != [r["case"] for r in runs[0]] for run in runs[1:]):
        raise ValueError("Saved runs contain different cases or ordering.")
    agg = update_results_csv(name, cfg, runs, saved)
    if plugin is not None:
        plugin.finish(cfg)
    print(
        f"{name}: reach={agg['reach']:.2f}% sr={agg['sr']:.2f}+/-{agg['sr_std']:.2f}% strict={agg['sr_strict']:.2f}% "
        f"time={agg['time_mean']:.4f}s -> {RESULTS_CSV.name}"
    )


def main() -> None:
    cfg = tyro.cli(Config)
    if not cfg.aggregate_only:
        wp.init()
    names = [cfg.config] if cfg.config else [n for n in CONFIGS if cfg.native_dir or "native" not in n]
    for name in names:
        assert name in CONFIGS, f"unknown config '{name}' (choose from {list(CONFIGS)})"
        run_config(cfg, name)


if __name__ == "__main__":
    main()
