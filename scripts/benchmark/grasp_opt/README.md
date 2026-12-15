# Grasp Optimization Benchmark

The BODex paper's protocol ([ICRA 2025](https://arxiv.org/abs/2412.16490), Tables II–III): RoboKit's BODex-style
optimizer and LM/GD baselines (mesh or SDF collision) against BODex rerun on the same GPU. All are scored by the
paper's own evaluator. Everything but BODex runs on RoboKit alone.

## Data

- Objects: BODex's DGN_2k, 2,397 objects × 4 scales (0.06–0.12) = 9,588 floating scenes, 10 grasps each: 95,880 per run.
- Hands: Allegro and Shadow, floating, as MuJoCo Menagerie models from DexGraspBench.

## Protocol

- Scoring: [DexGraspBench](https://github.com/JYChen18/DexGraspBench) `baseline` (`9c961a4`), the paper's version:
  30 g object, friction 0.6/0.02, hand moves pre-grasp → grasp → squeeze, then six external forces in turn. A grasp
  succeeds if the object stays within 5 cm and 15°.
- Timing: solver time only, after an untimed warm-up per batch size. Scene loading (SDF baking, BODex's world update and
  its seed points on the object's inflated hull) is outside it.

## Methods

- `QP`: BODex's method on RoboKit's `GraspOptimizer` (`presets.build_wrench_qp_config`), coarse to fine, 100 scenes
  per solve.
  - Coarse, 16 seeds per grasp from BODex's seeder, on BODex's hand spheres and the object's 64³ SDF. 48 LM
    iterations hold BODex's contact spheres 1 cm off the object under its wrench-QP energy (`GraspWrenchCost`: a Warp
    ADMM QP per disturbance wrench, envelope-theorem gradient). Then 16 close them onto the contacts they planned.
    Every stage keeps the hand's links BODex's 2 mm hand–hand activation apart.
  - Fine, on DexGraspBench's own hand (its MJCF collision geoms: capsule fingertips, mesh hulls, boxes) and the
    object's exact mesh near its surface. BODex's ranking keeps each grasp's 2 best seeds: least worst-case wrench
    error among those touching (1 cm mean) and penetrating nowhere (1 mm). 16 iterations move their fingers, the
    wrist held, until every fingertip touches the object. Each fingertip stays clear of the hand's other links
    (`SelfCollisionCost` on `"geom"`: the distance MuJoCo Warp collides them at, by its ported colliders). The ranking
    then keeps the better one.
  - Squeeze: the joints along `J^T n` until the fingertips would sink 1 cm, the depth of BODex's `2 grasp - pre`.
- `LM-*`, `GD-*`: graspkit 0.1.0's optimizer on RoboKit's `GraspOptimizer` (`BaselineGraspOptimizer`), mesh or SDF
  collision: its floating-hand seeds, contact candidates and weights. LM keeps the best of 24 seeds per grasp and draws
  the fingertips onto the object (`LinkTouchCost`). GD anneals 6,000 iterations. Pre-grasp and squeeze scale the grasp
  joints by 0.9 and 1.1, the paper's rule for baselines.
- `BODex`: [`06b9a3c`](https://github.com/JYChen18/BODex), its `sim_<hand>/fc.yml`, 40 scenes per solve; its own
  pre-grasp, grasp and squeeze.

## Metrics

Paper names in brackets. ↑ higher is better, ↓ lower.

- `success_percent` [SSR]: grasps that hold under all six forces (%) ↑
- `grasps_per_s` [S]: grasps per second of solver time ↑
- `pen_mm` [PD], `self_pen_mm` [SPD]: max hand–object and hand–hand penetration (mm) ↓
- `cdc_mm` [CDC]: max − min contact distance across fingers (mm) ↓
- `fvr_percent` [FVR]: variance on the first principal component of the grasps (%) ↓
- `obj_success_percent`, `contact_dist_mm`: scenes with any success (%) ↑, mean finger–object gap (mm) ↓

Paper BODex: Allegro SSR 79.9, S 61.5, PD 0.51, CDC 2.98, SPD 0.01, FVR 33.2; Shadow SSR 75.8, S 49.8, PD 0.66, CDC 2.83
(RTX 3090).

## Run

```shell
uv run scripts/benchmark/grasp_opt/setup_data.py  # DGN_2k (2.4 GB) as an asset; DexGraspBench, BODex in ~/.robokit
uv run scripts/benchmark/grasp_opt/run_benchmark.py  # RoboKit -> ~/.robokit/runs/benchmark/grasp_opt/<hand>/<method>/
CUDA_HOME=/usr/local/cuda-12.2 CC=gcc-11 CXX=g++-11 uv run scripts/benchmark/grasp_opt/run_bodex.py
uv run scripts/benchmark/grasp_opt/eval.py  # scores every run into results.csv
```

`eval.py` replaces each run's (hand, method) row in `results.csv` and prints the table; `results_notes.csv` holds the
paper's BODex numbers, transcribed. `--num-objects N` (both runners) takes an evenly spaced subset. Eval takes ~45 min
per full run (~95k grasps) on 24 cores. All twelve runs take ~12 h on one RTX 3090: RoboKit's ten ~1.5 h, BODex's two
~2 h, eval ~9 h. BODex JIT-compiles cuRobo's CUDA kernels on first use; nvcc 12.2 needs gcc ≤ 12. A conda
`cuda-toolkit` keeps its headers in `targets/` and ships its own gcc: also set
`CPATH=$CUDA_HOME/targets/x86_64-linux/include` and point `CC`/`CXX` at the system compiler.
