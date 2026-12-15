# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "torch==2.2.2",
#   "numpy==1.26.4",
#   "torch-scatter==2.1.2",
#   "coal==3.0.1",
#   "cmeel-eigen",
#   "warp-lang==1.5.1",
#   "pybind11",
#   "ninja",
#   "setuptools",
#   "networkx",
#   "numpy-quaternion",
#   "pyyaml",
#   "trimesh",
#   "yourdfpy",
#   "scipy",
#   "tqdm",
#   "importlib_resources",
#   "scikit-image",
#   "transforms3d",
#   "tyro",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu121"
# url = "https://download.pytorch.org/whl/cu121"
# explicit = true
#
# [tool.uv]
# python-preference = "only-managed"  # compiling extensions needs Python headers, which system Pythons may lack
# find-links = ["https://data.pyg.org/whl/torch-2.2.0+cu121.html"]  # torch-scatter
# override-dependencies = ["numpy==1.26.4"]  # the coal wheel's boost wants numpy 2 for Python bindings we never load
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu121" }
# ///
r"""Synthesize grasps on the BODex benchmark by running BODex itself with the paper's configs, for `eval.py`.

Usage:
    CUDA_HOME=/usr/local/cuda-12.2 CC=gcc-11 CXX=g++-11 uv run scripts/benchmark/grasp_opt/run_bodex.py
    CUDA_HOME=/usr/local/cuda-12.2 CC=gcc-11 CXX=g++-11 uv run scripts/benchmark/grasp_opt/run_bodex.py \
        --hands shadow --num-objects 20
"""

import importlib.util
import json
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.cpp_extension import load

from robokit.assets import RUNS_DIR


ROOT = Path(__file__).resolve().parent
BODEX = Path.home() / ".robokit/grasp_opt/BODex"  # setup_data.py's; this env has no robokit for ROBOKIT_HOME
OBJECTS = BODEX / "src/curobo/content/assets/object/DGN_2k"  # links to setup_data.py's objects
OUTPUTS = RUNS_DIR / "benchmark/grasp_opt"
HANDS = {"shadow": "sim_shadow/fc.yml", "allegro": "sim_allegro/fc.yml"}


@dataclass
class Config:
    hands: tuple[str, ...] = tuple(HANDS)
    num_objects: int = 0
    """Evenly spaced subset of the 2,397 objects, the same as run_benchmark.py's; 0 uses all of them."""
    grasps_per_scene: int = 10
    parallel_world: int = 40
    """Scenes per solve, as in BODex's README."""


def main(cfg: Config) -> None:
    # BODex's coal wrapper, built against the coal wheel's bundled prefix (BODex's own setup.py wants conda)
    prefix = Path(sysconfig.get_paths()["purelib"]) / "cmeel.prefix"
    build = BODEX.parent / "build/coal_openmp_wrapper"
    build.mkdir(parents=True, exist_ok=True)
    sys.modules["coal_openmp_wrapper"] = load(
        name="coal_openmp_wrapper",
        sources=[str(BODEX / "src/curobo/geom/cpp/coal_parallel.cpp")],
        extra_include_paths=[str(prefix / "include"), str(prefix / "include/eigen3")],
        extra_cflags=[
            "-fopenmp",
            "-O3",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
        ],  # coal's ABI, not torch 2.2's; no torch API used
        extra_ldflags=[f"-L{prefix / 'lib'}", f"-Wl,-rpath,{prefix / 'lib'}", "-lcoal", "-fopenmp"],
        build_directory=str(build),
    )
    sys.path.insert(0, str(BODEX / "src"))
    from curobo.geom.sdf.world import WorldConfig
    from curobo.util.logger import setup_logger
    from curobo.util.world_cfg_generator import WorldConfigDataset, _world_config_collate_fn
    from curobo.util_file import get_manip_configs_path, join_path, load_yaml
    from curobo.wrap.reacher.grasp_solver import GraspSolver, GraspSolverConfig

    setup_logger("warn")
    torch.manual_seed(123)  # BODex's seed
    np.random.seed(123)  # noqa: NPY002  (third-party code draws from NumPy's global state)
    objects = sorted(json.loads((OBJECTS / "valid_split/all.json").read_text()))
    if cfg.num_objects:
        objects = objects[:: len(objects) // cfg.num_objects][: cfg.num_objects]
    scene_paths = [str(p) for obj in objects for p in sorted((OBJECTS / "scene_cfg" / obj / "floating").glob("*.npy"))]
    # robokit's benchmark helpers from its source: this env's Warp (BODex's 1.5.1) is too old for the package itself
    spec = importlib.util.spec_from_file_location(
        "benchmark_utils", ROOT.parents[2] / "src/robokit/utils/benchmark_utils.py"
    )
    assert spec is not None
    assert spec.loader is not None
    bu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bu)
    commit = subprocess.run(
        ["git", "-C", str(BODEX), "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
    )
    print(f"{len(objects)} objects, {len(scene_paths)} scenes x {cfg.grasps_per_scene} grasps")

    for hand in cfg.hands:
        manip_config = load_yaml(join_path(get_manip_configs_path(), HANDS[hand]))
        manip_config["seed_num"] = cfg.grasps_per_scene
        dataset = WorldConfigDataset("scene_cfg", manip_config["world"]["template_path"], None, None)
        dataset.scene_path_lst = scene_paths  # our subset in our order, not BODex's shuffled glob
        loader = torch.utils.data.DataLoader(dataset, cfg.parallel_world, collate_fn=_world_config_collate_fn)
        out = OUTPUTS / hand / "BODex"
        shutil.rmtree(out, ignore_errors=True)
        solver, times = None, []
        for b, info in enumerate(loader):
            if solver is None:
                solver = GraspSolver(
                    GraspSolverConfig.load_from_robot_config(
                        world_model=info["world_cfg"],
                        manip_name_list=info["manip_name"],
                        manip_config_data=manip_config,
                        obj_gravity_center=info["obj_gravity_center"],
                        obj_obb_length=info["obj_obb_length"],
                        use_cuda_graph=False,
                        store_debug=False,
                    )
                )
                solver.solve_batch_env(return_seeds=solver.num_seeds)  # untimed warm-up: kernel builds
            # every solve follows a world update, as in BODex's loop: it resets the cost's contact-query state
            world_model = [WorldConfig.from_dict(c) for c in info["world_cfg"]]
            solver.update_world(world_model, info["obj_gravity_center"], info["obj_obb_length"], info["manip_name"])
            ms, result = bu.time_ms(lambda: solver.solve_batch_env(return_seeds=solver.num_seeds), iters=1, warmup=0)
            times.append(float(ms[0]) / 1e3)
            # pre-grasp and grasp from the solver, squeeze mirrored past the grasp, as BODex's plan_batch_env.py
            pose = result.solution
            squeeze = torch.cat([pose[..., 1, :7], 2 * pose[..., 1, 7:] - pose[..., 0, 7:]], -1)
            robot_pose = torch.cat([pose, squeeze[..., None, :]], -2).cpu().numpy()  # (worlds, seeds, 3, dof)
            for scene_path, scene_pose in zip(info["scene_path"], robot_pose):
                obj, scale_name = Path(scene_path).parts[-3], Path(scene_path).stem
                scene = np.load(scene_path, allow_pickle=True).item()["scene"][obj]
                raw = {  # what DexGraspBench's `BODex` formatter reads
                    "robot_pose": scene_pose[None],
                    "obj_pose": scene["pose"][None],
                    "obj_scale": scene["scale"][:1],
                    "obj_path": [str(OBJECTS / "processed_data" / obj / "mesh/simplified.obj")],
                }
                (out / "raw" / obj).mkdir(parents=True, exist_ok=True)
                np.save(out / "raw" / obj / f"{scale_name}_grasp.npy", raw)
            print(f"[{hand} BODex] batch {b + 1}/{len(loader)} solve={times[-1]:.2f}s")
        timing = {
            "grasps": len(scene_paths) * cfg.grasps_per_scene,
            "time_s": sum(times),
            "scenes_per_solve": cfg.parallel_world,
            "seed": 123,  # BODex's, set above
            **bu.run_info(),
            "commit": f"BODex {commit.stdout.strip()}",
        }
        (out / "timing.json").write_text(json.dumps(timing, indent=1))
        print(f"[{hand} BODex] {timing['grasps']} grasps in {timing['time_s']:.1f}s -> {out}")
        del solver
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(tyro.cli(Config))
