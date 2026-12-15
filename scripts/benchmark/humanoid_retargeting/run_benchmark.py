# /// script
# dependencies = [
#   "robokit[pt-cu126]",
#   "warp-lang==1.13.0",
#   "general_motion_retargeting @ git+https://github.com/YanjieZe/GMR.git@bb1bbe40774794fceb2a7c579a3464a28e68c844",
#   "tabulate",
#   "tyro",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# robokit = { path = "../../..", editable = true }
# torch = { index = "pytorch-cu126" }
# ///
"""Compare RoboKit/GMR online human-to-G1 retargeting on AMASS SFU (`load_clip`): results.csv, solutions in `RUNS_DIR`.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run scripts/benchmark/humanoid_retargeting/run_benchmark.py
"""

import csv
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tyro
import warp as wp
from general_motion_retargeting import IK_CONFIG_DICT, ROBOT_XML_DICT, GeneralMotionRetargeting
from tabulate import tabulate

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import FPS, amass
from robokit.assets.robots.humanoids import unitree_g1
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline, HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx, g1_smplx_online
from robokit.robo import Robot


# GMR pip omits assets/configs; our g1_mocap_29dof.xml and gmr_smplx_to_g1.json match pinned copies.
G1_MJCF = unitree_g1.URDF_PATH.parent / "g1_mocap_29dof.xml"
ROBOT_XML_DICT["unitree_g1"] = G1_MJCF
IK_CONFIG_DICT["smplx"]["unitree_g1"] = Path(__file__).parent / "gmr_smplx_to_g1.json"
GMR_JOINTS = list(json.loads(IK_CONFIG_DICT["smplx"]["unitree_g1"].read_text())["human_scale_table"])  # what it reads

COLUMNS = ["method", "sequence", "frames", "time_ms", "time_ms_p95"]  # then `compute_metrics_numpy`'s
# on the ALL rows: the half-width of each metric's 95% CI, bootstrapped over sequences
CI_COLUMNS = ["time_ms", "mpjpe_m", "wa_mpjpe_m", "joint_acc"]


@dataclass
class Config:
    methods: tuple[str, ...] = ("RoboKit", "GMR")
    num_runs: int = 3
    csv_path: str = str(Path(__file__).parent / "results.csv")


def main(cfg: Config) -> None:
    names = amass.clip_names()  # its SFU subset
    robot = Robot.load(str(unitree_g1.URDF_PATH), load_meshes=True)
    scorer = HumanoidRetargeterOffline(g1_smplx, device="cpu")  # its metrics, at the online preset's links
    outputs = RUNS_DIR / "benchmark/humanoid_retargeting"
    outputs.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, name in enumerate(names):
        sequence = name.split("/")[-1]
        T_world_human, height = amass.load_clip(name, GMR_JOINTS)
        frames = [{n: (T[j, :3], T[j, 3:]) for j, n in enumerate(GMR_JOINTS)} for T in T_world_human]
        human = amass.load_clip(name, scorer.human_joint_names)[0]
        print(f"[{index + 1}/{len(names)}] {sequence}: {len(frames)} frames at {FPS} fps")
        for method in cfg.methods:
            times = []
            if method == "RoboKit":
                retargeter = HumanoidRetargeterOnline(g1_smplx_online, device="cuda:0", robot=robot)
                retargeter.warmup(1)
                heights = np.array([height], dtype=np.float32)
                T_human = amass.load_clip(name, retargeter.human_joint_names)[0].astype(np.float32)
                for _ in range(cfg.num_runs):
                    retargeter.reset()
                    qpos = []
                    for T in T_human:
                        start = time.perf_counter()
                        qpos.append(retargeter.solve_numpy(T[None], heights)[0])
                        wp.synchronize()
                        times.append((time.perf_counter() - start) * 1000.0)
            else:
                gmr = GeneralMotionRetargeting(
                    src_human="smplx",
                    tgt_robot="unitree_g1",
                    actual_human_height=height,
                    solver="daqp",
                    damping=0.5,
                    verbose=False,
                )
                gmr.retarget({k: list(v) for k, v in frames[0].items()}, offset_to_ground=True)  # untimed warmup
                for _ in range(cfg.num_runs):
                    gmr.setup_retarget_configuration()
                    qpos = []
                    for frame in frames:
                        start = time.perf_counter()
                        qpos.append(gmr.retarget({k: list(v) for k, v in frame.items()}, offset_to_ground=True))
                        times.append((time.perf_counter() - start) * 1000.0)
            qpos = np.stack(qpos).astype(np.float32)
            row = {"method": method, "sequence": sequence, "frames": len(frames), "time_ms": float(np.mean(times))}
            row["time_ms_p95"] = float(np.percentile(times, 95))
            rows.append(row | scorer.compute_metrics_numpy(qpos, human, FPS, links=g1_smplx_online.links))
            np.savez(outputs / f"{sequence}.{method}.npz", qpos=qpos, metrics=json.dumps(rows[-1]))
            print(f"  {method}: {row['time_ms']:.2f} ms/frame, {rows[-1]['mpjpe_m'] * 100:.2f} cm")

    # overall: the mean over sequences, except the worst maxima; per-sequence rows leave the CIs empty
    resamples = np.random.default_rng(0).integers(len(names), size=(1000, len(names)))
    for method in cfg.methods:
        mine = [r for r in rows if r["method"] == method]
        overall = {k: float(np.mean([r[k] for r in mine])) for k in mine[0] if k not in COLUMNS[:3]}
        overall |= {k: max(r[k] for r in mine) for k in ("limit_max_exceed_rad", "max_joint_vel")}
        for column in CI_COLUMNS:
            boot = np.array([r[column] for r in mine])[resamples].mean(1)
            overall[f"{column}_ci95"] = float(np.percentile(boot, 97.5) - np.percentile(boot, 2.5)) / 2
        rows.append({"method": method, "sequence": "ALL", "frames": sum(r["frames"] for r in mine)} | overall)
    columns = list(rows[-1])
    table = [[r.get(c, "") for c in columns] for r in rows]
    print(tabulate([t for t in table if t[1] == "ALL"], headers=columns, floatfmt=".4g"))
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False
    )
    cpu = [line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
    git = ["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"]
    commit = subprocess.run(git, capture_output=True, text=True, check=False).stdout.strip()
    with open(cfg.csv_path, "w", newline="") as handle:
        handle.write(
            f"# gpu={gpu.stdout.splitlines()[0].strip() if gpu.stdout else 'unknown'}"
            f" | cpu={cpu[0].split(':', 1)[1].strip() if cpu else 'unknown'}"
            f" | commit={commit or 'unknown'}"
            f" | date={datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
        )
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(table)
    print(f"saved {cfg.csv_path}")


if __name__ == "__main__":
    main(tyro.cli(Config))
