# Hand-Eye Calibration Benchmark

Camera extrinsic calibration from robot masks (optionally depth): RoboKit vs EasyHEC.

## Data

- Synthetic ManiSkill scenes (Panda, SO100), rendered on the fly with ground-truth extrinsics.
- 4 presets, one calibration problem each: `panda-easy`, `panda-hard`, `so100-easy`, `so100-hard`.
- Easy: 5 frames, initial error 10 cm / 15°, clean masks, joints and intrinsics.
- Hard: 15 (Panda) / 10 (SO100) frames, initial error 35 cm / 45° (Panda) or 20 cm / 30° (SO100). Masks dilated 3 px with 0.5% dropout, joint noise 0.003 rad + bias 0.002 rad, 0.5% intrinsic error.

## Protocol

- Scene: every method starts from the same perturbed initial pose.
- Timing: one warm solve per method is untimed.
- Scoring: one error against the ground-truth extrinsic; mean ± std over 5 runs.

## Methods

- RoboKit: `HandEyeCalibrator` with its shipped presets, `rgb` (masks), `rgbd` (masks and depth) and `depth`;
  `RoboKit-Single` is an ablation with only the full-resolution level.
- EasyHEC (`easyhec`): mask-only, its `optimize` with 5,000 iterations, learning rate 3e-3, early stop after 200.

## Metrics

- `time_s`: solve time (s) ↓
- `trans_err_cm` / `rot_err_deg`: translation (cm) / rotation (deg) error vs ground truth ↓
- `*_std`: std over runs

## Run

```shell
uv run scripts/benchmark/hand_eye_calibration/run_benchmark.py panda-easy
```

One GPU; RoboKit takes seconds, EasyHEC minutes per run (~1 h for all four presets). `inspect_cases.py <preset>` shows samples and solved cameras.
