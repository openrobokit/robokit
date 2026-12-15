# Humanoid Retargeting Benchmark

Frame-by-frame retargeting of human motion onto the Unitree G1: RoboKit vs GMR.

## Data

- AMASS SFU subset: 44 sequences at 30 fps, SMPL+H, from `amass.load_clip` as `10_datasets.py` reads it.

## Protocol

- Trials: each method solves every frame online, 3 runs; the last run is scored.
- Timing: after one untimed warmup frame; times pool all runs.
- Scoring: `HumanoidRetargeterOffline.compute_metrics_numpy` scores both on our G1 URDF, at the preset's links.
  It compares the knees, elbows and wrists with the human's, scaled by robot/human shank length.
  - `ALL` rows: mean over sequences, with 95% CIs bootstrapped over sequences.

## Methods

- RoboKit: the default online config on `presets.g1.G1_LINKS`, offsets from both T-poses; nothing is tuned on these clips.
- GMR: pinned commit, run on our G1 model, fed the same `load_clip` joints its config maps.

## Metrics

- `time_ms` (`_p95`): per-frame solve time (ms) ↓
- `mpjpe_m`: knee, elbow and wrist error about their centroid vs the scaled human (m) ↓
- `wa_mpjpe_m`: the same in the world after one similarity alignment per 100 frames, so base height and drift count (m) ↓
- `bone_err_deg`: the trunk's (mid-hips to mid-shoulders), upper arms', forearms', thighs' and shins' world directions vs the human's, no offset fitted (deg) ↓
- `limit_violation_ratio` / `limit_max_exceed_rad`: share of joint values outside URDF limits / worst excess ↓
- `foot_skate_mps` / `skate_ratio`: the ankle's horizontal speed while the human's foot is down / share over 0.1 m/s ↓
- `foot_float_m`: the leg's lowest visual mesh point below the knee (the foot), above the floor (z = 0) then (m) ↓
- `joint_acc` / `joint_jerk` / `max_joint_vel`: joint smoothness at 30 fps ↓
- `floor_ratio` / `floor_depth_m`: share of frames whose lowest visual mesh point is over 1 cm under the floor / its mean depth (m) ↓
- `*_ci95`: 95% CI half-width (`ALL` rows only)

## Run

```shell
CUDA_VISIBLE_DEVICES=0 uv run scripts/benchmark/humanoid_retargeting/run_benchmark.py
```

~10 min on an RTX 3090, mostly GMR. `inspect_cases.py` plays both solves over the human's joints.

Means over the 44 sequences, RoboKit vs GMR: better on time, MPJPE (4.2 vs 6.4 cm), WA-MPJPE and bone direction
(6.3 vs 10.4°). It is also better on foot float (4.5 vs 6.7 cm), joint acceleration, jerk (677 vs 717) and peak
joint speed. It leaves 0.004% of frames through the floor (GMR 4.2%). It is worse on foot skate (9.1 vs 7.7 cm/s) and
skate ratio (0.34 vs 0.22).
