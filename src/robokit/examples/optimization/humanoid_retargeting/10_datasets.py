# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[pt-cu126,mj]", "joblib>=1.2", "imageio-ffmpeg>=0.5"]  # mj: rendering; joblib: OMOMO
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""Dataset example: a dataset's clips retargeted onto any humanoid preset in one batch, scored, saved, then rendered.

Usage:
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py solve  # LAFAN1 on the G1
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py render  # its clips, one mp4 each
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py solve --dataset omomo --robot h1_2
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py solve --dataset bones_seed --robot t1
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py solve --clips '*_subject5'  # benchmark
    uv run src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py solve --mode self_collision
    # AIST++, AMASS need SMPL+H body models, OMOMO, RoboMoCap SMPL-X (docs/guide/assets.md#user-provided-body-models)
    # BONES-SEED is gated: accept its terms on Hugging Face first; LAFAN1 has presets for g1 to gr3 only
"""

import fnmatch
import importlib
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Annotated, List, Literal, Union


os.environ.setdefault("MUJOCO_GL", "egl")  # headless; before mujoco is imported

import imageio_ffmpeg
import mujoco
import numpy as np
import tyro
import warp as wp

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import FPS, BodyDataset
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline, HumanoidRetargeterOfflineConfig
from robokit.robo import Robot
from robokit.sim import RenderConfig, build_sim, mjcf_scene
from robokit.utils.padding_utils import pad_clips, unpad


Humanoid = Literal[
    "g1", "h1", "h1_2", "t1", "k1", "toddy", "pm01", "bhl", "adam_lite", "talos", "gr3",
    "n1", "hi", "kuavo", "tienkung", "h2", "x2", "a3", "apollo", "t2",
]  # fmt: skip
"""Each robot's presets module in `robokit.helpers.humanoid_retargeting.presets`."""
Mode = Literal["kinematics", "self_collision"]
"""kinematics: the robot's preset; self_collision: its `_sc` preset (with collision spheres), also clear of itself."""
SKELETONS = {"lafan1": "lafan1", "bones_seed": "soma"}  # each dataset's preset skeleton; the others are SMPL-X's
OUT = RUNS_DIR / "humanoid_datasets"  # <dataset>/<robot>/<mode>/<clip>.npz


@dataclass
class Solve:
    """Retarget a dataset's clips onto a robot in one batch; print the frames per second and mean metrics, save each."""

    dataset: BodyDataset = "lafan1"
    robot: Humanoid = "g1"
    mode: Mode = "kinematics"
    clips: str = "*"
    """The dataset's clips, a glob over their names: LAFAN1's `*_subject5` are the benchmark's test clips."""


@dataclass
class Render:
    """Render the saved clips of a dataset, robot and mode headless with MuJoCo: one mp4 each, beside its npz."""

    dataset: BodyDataset = "lafan1"
    robot: Humanoid = "g1"
    mode: Mode = "kinematics"
    clips: str = "*"
    """The saved clips, a glob over their names."""
    seconds: float = 0.0
    """Each clip's middle seconds, 0 for all of it."""
    width: int = 320
    height: int = 240
    workers: int = 8
    """Processes, each with its own renderer."""


def preset(dataset: BodyDataset, robot: Humanoid, mode: Mode) -> HumanoidRetargeterOfflineConfig:
    """The robot's preset for the dataset's skeleton, `_sc` in self-collision mode."""
    module = importlib.import_module(f"robokit.helpers.humanoid_retargeting.presets.{robot}")
    return getattr(module, f"{robot}_{SKELETONS.get(dataset, 'smplx')}{'_sc' if mode == 'self_collision' else ''}")


def solve(config: Solve) -> None:
    """Load the clips, retarget them at once, score each against its human and save it."""
    wp.config.log_level = wp.LOG_WARNING  # no per-module load lines
    wp.init()

    # --- retargeting: the robot's preset for the dataset's skeleton ---
    retargeter_config = preset(config.dataset, config.robot, config.mode)
    retargeter = HumanoidRetargeterOffline(retargeter_config, device="cuda:0" if wp.is_cuda_available() else "cpu")

    # --- motions: the dataset's clips -> padded transform arrays ---
    module = importlib.import_module(f"robokit.assets.datasets.{config.dataset}")
    names = fnmatch.filter(module.clip_names(), config.clips)
    clips = [module.load_clip(name, retargeter.human_joint_names) for name in names]
    T_world_human, lengths = pad_clips([T for T, _ in clips])
    heights = np.array([height or retargeter_config.human_height_assumption for _, height in clips])

    # --- solve: every clip at once, timed after a warm-up call ---
    retargeter.solve_numpy(T_world_human, lengths, heights)  # the first call pays one-time costs
    start = time.perf_counter()
    results = unpad(retargeter.solve_numpy(T_world_human, lengths, heights), lengths)
    seconds = time.perf_counter() - start
    print(f"{len(names)} clips, {lengths.sum():,} frames in {seconds:.2f} s ({lengths.sum() / seconds:,.0f} FPS)")

    # --- metrics: each clip against its human ---
    scores = [retargeter.compute_metrics_numpy(q, T) for q, (T, _) in zip(results, clips)]
    for key in scores[0]:  # the benchmark's: means, the worst clip's maxima
        print(f"  {key}: {(max if 'max' in key else np.mean)([score[key] for score in scores]):.4g}")

    # --- save ---
    out = OUT / config.dataset / config.robot / config.mode
    for name, (T, _), q in zip(names, clips, results):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"{name}.npz", qpos=q, human=T[:, :, :3])
    print(f"saved in {out}")


def render(config: Render) -> None:
    """Split the saved clips among the workers; print the frames per second."""
    root = OUT / config.dataset / config.robot / config.mode
    clips = fnmatch.filter(
        sorted(p.relative_to(root).with_suffix("").as_posix() for p in root.rglob("*.npz")), config.clips
    )
    if not clips:
        raise SystemExit(f"no clips in {root}: run `solve` with the same dataset, robot and mode first")
    start = time.perf_counter()
    with ProcessPoolExecutor(config.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        frames = sum(
            pool.map(draw, [config] * config.workers, [clips[i :: config.workers] for i in range(config.workers)])
        )
    seconds = time.perf_counter() - start
    print(f"{len(clips)} clips, {frames:,} frames in {seconds:.1f} s ({frames / seconds:,.0f} FPS), mp4s in {root}")


def draw(config: Render, clips: List[str]) -> int:
    """Render clips in one process: the robot in robokit's procedural scene, the camera following its pelvis."""
    # --- scene: the robot (a URDF, or an MJCF: Kuavo, Apollo) free above the procedural floor, its sun following it ---
    path = str(preset(config.dataset, config.robot, config.mode).urdf_path)
    robot = mjcf_scene.build_robot_spec(path).worldbody.first_body()
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in robot.joints):
        robot.add_freejoint()
    mjcf_scene.directional_light(robot, pos=(1, -1, 4), dir=(-0.24, 0.24, -0.94), diffuse=(0.4, 0.4, 0.4),
                                 castshadow=True, mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK)  # fmt: skip
    spec = mjcf_scene.procedural_spec(config.dataset, 1 / FPS)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), material="grid")
    azimuth, elevation = np.radians(120), np.radians(-10)
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([np.sin(azimuth), -np.cos(azimuth), 0])
    spec.worldbody.add_camera(name="follow", xyaxes=(*right, *np.cross(-forward, right)))  # moved each frame
    spec.worldbody.add_frame().attach_body(robot, "", "")
    model = mjcf_scene.compile_with_lighting(spec)
    model.vis.map.shadowclip = 3  # the shadow box covers the view, or the floor beyond it speckles
    sim = build_sim(model, "mujoco", 1, device="cpu", cpu_state=True)
    camera = RenderConfig("follow", (config.width, config.height), renderer="gl").build(sim)
    state = sim.data.torch.qpos[0].numpy()  # the sim's own qpos
    joints = [
        model.joint(name).qposadr[0] for name in Robot.load(path).spec.actuated_joint_names
    ]  # in the solve's order
    base_qpos = model.jnt_qposadr[list(model.jnt_type).index(mujoco.mjtJoint.mjJNT_FREE)]

    # --- clips: each one's frames, the camera easing after the pelvis 2 m away ---
    root, frames = OUT / config.dataset / config.robot / config.mode, 0
    for name in clips:
        qpos = np.load(root / f"{name}.npz")["qpos"]
        if config.seconds:
            count = min(len(qpos), round(config.seconds * FPS))
            qpos = qpos[(len(qpos) - count) // 2 :][:count]
        writer = imageio_ffmpeg.write_frames(str(root / f"{name}.mp4"), (config.width, config.height), fps=FPS,
                                             output_params=["-crf", "26", "-preset", "veryfast"])  # fmt: skip
        writer.send(None)
        look = qpos[0, :2].copy()
        for q in qpos:
            state[base_qpos : base_qpos + 7], state[joints] = q[:7], q[7:]
            look += 0.3 * (q[:2] - look)
            model.cam_pos[0] = (*look, 0.7) - 2.0 * forward
            sim.kinematics()  # also the camera and the light
            writer.send(np.ascontiguousarray(camera.render()[0].numpy()))
        writer.close()
        frames += len(qpos)
    camera.close()
    return frames


if __name__ == "__main__":
    config = tyro.cli(Union[Annotated[Solve, tyro.conf.subcommand("solve")],
                            Annotated[Render, tyro.conf.subcommand("render")]])  # fmt: skip
    if isinstance(config, Solve):
        solve(config)
    else:
        render(config)
