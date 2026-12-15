# IK Benchmark

Batched Franka Panda IK to one pose goal per instance: RoboKit vs cuRobo vs PyRoKi.

## Data

- Synthetic: random joint configurations within limits, FK'd to target poses; fresh targets each run.
- Batch sizes 1, 10, 100, 1000, 2000.

## Protocol

- Trials: 5 runs per solver and batch size.
- Timing: one batched solve is timed, warmup excluded.
- Scoring: one shared evaluator scores every solver's joints with the same FK and thresholds (5 mm, 0.05 rad).
  - Mean ± std over the 5 runs.

## Methods

- RoboKit: `IKSolver(presets.basic)`: 64 sampled candidates for 6 LM steps, the best 4 for 10 more, the best one
  returned; fused kernels in one CUDA graph.
- cuRobo 0.7.8: `franka.yml`, 16 seeds (PyRoKi's benchmark setting), collision and regularization off, CUDA graph. It
  targets `panda_hand`, as its Panda has no TCP frame.
- PyRoKi (`d139cbec`): the same schedule in jaxls, one `jax.jit` of a `vmap` over the batch.

## Metrics

- `time_ms`: wall time of one batched solve (ms) ↓
- `succ`: % of instances within both thresholds ↑
- `pos_err_mm` / `ori_err_rad`: 98th-percentile error over successful instances (mm / rad) ↓
- `*_std`: std over runs

## Run

```shell
uv run scripts/benchmark/ik/run_benchmark.py
```

~2 min on one GPU (110 s on an RTX A6000, after the first install). Each (solver, batch) row replaces its own in `results.csv`. `inspect_cases.py` shows saved per-instance results.
