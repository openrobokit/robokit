# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "numpy==1.26.4",
#   "torch==2.2.2",
#   "mujoco==3.2.7",  # last release with mjENBL_NATIVECCD, which `baseline` (Mar 2025) sets
#   "trimesh",
#   "hydra-core",
#   "transforms3d",
#   "matplotlib",
#   "scikit-learn",
#   "scipy",
#   "imageio",
#   "usd-core",
#   "qpsolvers[clarabel]",
#   "tabulate",
#   "tyro",
#   "robokit",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# robokit = { path = "../../..", editable = true }
# ///
"""Score every grasp run in `~/.robokit/runs/benchmark/grasp_opt/` with DexGraspBench's `baseline`, the BODex evaluator.

Usage:
    uv run scripts/benchmark/grasp_opt/eval.py
    uv run scripts/benchmark/grasp_opt/eval.py --runs shadow/LM-sdf allegro/BODex
"""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import tyro
from tabulate import tabulate

from robokit.assets import ROBOKIT_HOME, RUNS_DIR
from robokit.utils.benchmark_utils import write_csv


ROOT = Path(__file__).resolve().parent
DGB = ROBOKIT_HOME / "grasp_opt/DexGraspBench"  # from setup_data.py
OUTPUTS = RUNS_DIR / "benchmark/grasp_opt"
# DexGraspBench `stat` log line -> (column, scale): the paper's SSR %, PD/SPD/CDC mm and FVR %
STATS = {
    "Grasp success rate": ("success_percent", 100.0),
    "Object success rate": ("obj_success_percent", 100.0),
    "Penetration depth": ("pen_mm", 1000.0),
    "Self-penetration depth": ("self_pen_mm", 1000.0),
    "Contact consistency": ("cdc_mm", 1000.0),
    "Contact distance": ("contact_dist_mm", 1000.0),
    "Diversity": ("fvr_percent", 100.0),
}
COLUMNS = ["hand", "method", "grasps", "time_s", "grasps_per_s"] + [c for c, _ in STATS.values()] + ["gpu"]


@dataclass
class Config:
    runs: tuple[str, ...] = ()
    """`<hand>/<method>` folders under `~/.robokit/runs/benchmark/grasp_opt/`; empty scores all of them."""
    n_worker: int = os.cpu_count() or 1
    csv_path: str = str(ROOT / "results.csv")
    outputs: Path = OUTPUTS  # run_benchmark.py's `--outputs`


def main(cfg: Config) -> None:
    runs = cfg.runs or tuple(sorted(str(p.relative_to(cfg.outputs)) for p in cfg.outputs.glob("*/*") if p.is_dir()))
    env = {**os.environ, "MUJOCO_GL": "disable"}
    rows = []
    for run in runs:
        hand, method = run.split("/")
        save_dir = cfg.outputs / run
        # import mujoco without GL first: DexGraspBench forces MUJOCO_GL=osmesa, which needs libOSMesa, only to render
        hydra = [sys.executable, "-c", "import mujoco, runpy; runpy.run_path('src/main.py', run_name='__main__')"]
        hydra += [f"hand={hand}", f"save_dir={save_dir}", f"n_worker={cfg.n_worker}"]
        if method == "BODex":
            subprocess.run(
                [
                    *hydra,
                    "task=format",
                    "task.data_name=BODex",
                    f"task.data_path={save_dir / 'raw'}",
                    "task.max_num=-1",
                ],
                cwd=DGB,
                check=True,
                env=env,
            )
        subprocess.run([*hydra, "task=eval"], cwd=DGB, check=True, env=env)
        log = subprocess.run([*hydra, "task=stat"], cwd=DGB, check=True, env=env, capture_output=True, text=True).stdout
        print(log)
        timing = json.loads((save_dir / "timing.json").read_text())
        row = {"hand": hand, "method": method, "grasps": timing["grasps"], "time_s": timing["time_s"]}
        row["grasps_per_s"] = timing["grasps"] / timing["time_s"]
        for key, (column, scale) in STATS.items():
            value = re.search(rf"\] - {key}: \[?([-\d.e]+)", log).group(1)  # Diversity logs a list: keep its first
            row[column] = scale * float(value)
        # the solve's settings and where it ran, from its runner (BODex's records no CPU), not this machine
        row.update({k: timing.get(k, "unknown") for k in ("scenes_per_solve", "seed", "gpu", "cpu", "commit", "date")})
        rows.append(row)

    print(tabulate([[r[c] for c in COLUMNS] for r in rows], headers=COLUMNS, tablefmt="grid", floatfmt=".2f"))
    write_csv(cfg.csv_path, rows, key=["hand", "method"])
    print(f"saved {cfg.csv_path}")


if __name__ == "__main__":
    main(tyro.cli(Config))
