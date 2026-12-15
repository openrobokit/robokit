# Motion-Plan Benchmark

Franka Panda pose-goal trajectory optimization among obstacles: RoboKit vs cuRobo.

## Data

- MotionBenchMaker (799 problems) and MPiNets (1,791 problems) from the `robometrics` package.

## Protocol

- Settings: both plan with the same collision spheres; fingers fixed at each dataset's opening.
- Timing: only the solve is timed, after 3 warmup solves; cuRobo uses an external CUDA-synchronized timer.
- Scoring: one judge for both methods: reach, world/self collision, joint limits and dynamics, on cuRobo's 25 ms interpolation.
  - Mean ± std over 5 runs.

## Methods

- RoboKit: `SegmentMotionPlanner` with the shipped `pose_lbfgs` preset: 128 IK samples, then 4 L-BFGS trajectories of
  30 waypoints (100 iterations, up to 20 attempts).
- cuRobo 0.7.8: `MotionGen` with its own benchmark settings: 32 IK seeds, 4 trajectory seeds of 32 timesteps, 200
  fine-tune iterations, up to 20 attempts, CUDA graphs. Joint limits widened by 0.2 rad, as in its benchmark.

## Metrics

- `reach_percent`: % reaching the goal (≤5 mm, sin(angle/2) ≤0.05), collisions ignored ↑
- `success_percent`: % passing the full judge (0.2 rad limit tolerance) ↑
- `success_strict_percent`: same, zero limit tolerance ↑
- `time_mean_s` / `time_p98_s`: mean / 98th-percentile solve time (s), including failures ↓
- `time_success_*_s`: the same timer over common-judge successes only ↓
- `time_native_*_s`: cuRobo's internal `result.total_time` over native successes; unavailable in older logs ↓
- `motion_s` / `path_rad` / `jerk`: trajectory duration, joint path length, maximum absolute joint jerk (rad/s³); successes only ↓
- `velocity_mean_rad_s`: average absolute joint velocity over all saved timesteps and joints, including held frames ↓
- `acceleration_mean_rad_s2`: mean of each trajectory's maximum absolute joint acceleration ↓
- `position_error_mean_mm` / `rotation_error_mean`: end-effector error (mm / sin(angle/2)) ↓
- Trajectory metrics and pose errors use common-judge successes. Velocity/acceleration use the judge's five-point central derivatives with held endpoints; these explicit reductions are our interpretation of cuRobo's paper metrics.
- Each distribution has mean, across-problem std (`*_case_std*`), median, P75, P95 and P98. Each statistic is computed per run, then averaged over runs.
- `*_std`: population std across run statistics; `*_ci95`: Student-t 95% confidence-interval half-width for their mean (NaN for one run). Empty success sets report NaN quality statistics.

## Run

```shell
uv run scripts/benchmark/motion_plan/benchmark.py
```

~1 h on one GPU. `--sample-per-split 100` is a quick 200-case check. `inspect_cases.py` shows saved plans.

Recompute all metrics from existing `~/.robokit/runs/benchmark/motion_plan/*.run*.json` and matching metadata on CPU, using the existing benchmark environment:

```shell
uv run --no-sync -m scripts.benchmark.motion_plan.benchmark --aggregate-only --output-dir /path/to/saved/experiment
```

Use the saved run count, seed and `sample_per_split`. The rows take their settings, GPU, CPU, commit and date from the first saved run's metadata. It checks source/dataset hashes and case identities, and reconstructs missing velocity/acceleration and pose-error fields from saved plans and judge results. It does not load datasets, initialize CUDA or run planners.
