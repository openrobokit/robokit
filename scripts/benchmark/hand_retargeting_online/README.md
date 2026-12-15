# Hand Retargeting (Online) Benchmark

Frame-by-frame retargeting of human right hands from thirteen hand-object datasets onto the Shadow hand: RoboKit vs DexPilot
and dex-retargeting (position).

## Data

- DexYCB: 501 right-hand captures, 31,750 frames (CC BY-NC 4.0).
- The other twelve: each release's right hands, from each one's `robokit.assets.datasets` module
  (MANO from your local copy; ARCTIC and GRAB need MPI logins, `<NAME>_USERNAME`/`_PASSWORD`). Clips are taken in a
  fixed shuffled order (seed 0) until 30,000 frames (`--max-frames 30000`):

| Dataset | License | Clips | Frames | Pinch | Open |
| --- | --- | --- | --- | --- | --- |
| OakInk v1 | CC BY-NC-SA 3.0 | 375 | 30,047 | 155 | 248 |
| OakInk2 | CC BY-SA 4.0 | 12 | 30,407 | 9 | 11 |
| GigaHands | CC BY-NC 4.0 | 123 | 30,291 | 87 | 46 |
| TACO | CC BY 4.0 | 193 | 30,082 | 130 | 57 |
| ARCTIC | ARCTIC (non-commercial) | 43 | 30,189 | 33 | 43 |
| GRAB | GRAB (non-commercial) | 103 | 30,046 | 73 | 75 |
| HOT3D | CC BY-NC-SA 4.0 (hands) | 200 | 30,000 | 141 | 98 |
| H2O | CC BY-NC 4.0 | 49 | 30,300 | 41 | 46 |
| HO-3D v3 | HO-3D (academic, no redistribution) | 38 | 31,029 | 18 | 25 |
| HOI4D | CC BY-NC 4.0 | 96 | 30,314 | 88 | 81 |
| ParaHome | CC BY-NC-SA 4.0 | 7 | 30,021 | 7 | 7 |
| HO-Cap | CC BY 4.0 | 28 | 30,471 | 15 | 27 |

- Pinch / open events come from the human hand: per capture, the closest thumb–index gap under 3 cm and the widest over 8 cm (DexYCB: 291 pinch, 351 open).

## Protocol

- Data: causal; each method sees one frame at a time and resets at each capture start.
- Timing: warmup is untimed.
- Scoring: one shared evaluator: robot FK places the fingertips about the wrist; these are compared with the human fingertips, scaled by a neutral robot/human span ratio.
  - 95% CIs bootstrapped over captures (1,000 resamples).

## Methods

- RoboKit: `HandRetargeterOnline` with the shipped `shadow.online` preset, tuned on DexYCB subjects 01/02 (part of the
  501 captures).
- DexPilot: dex-retargeting's stock `dexpilot` config for the Shadow hand.
- dex-retargeting (position): its stock position config for the Shadow hand.

## Metrics

- `time_ms` (`_median`, `_p95`): per-frame solve time (ms) ↓
- `pos_err_m` (`_p95`): fingertip position error vs the scaled human, wrist-relative (m) ↓
- `pinch_success_percent`: % of pinch events where the robot's thumb meets a finger (<3 cm) within 40 frames ↑
- `pinch_same_frame_percent`: % of pinch events where the robot's thumb and index tips are within 3 cm on that frame ↑
- `open_success_percent`: % of open events where all robot thumb–finger gaps exceed 8 cm ↑
- `joint_vel` / `joint_acc`: mean absolute joint velocity (rad/s) / acceleration (rad/s²) at 30 fps ↓
- `deadline_30hz_miss_percent`: % of frames, first frames included, whose solve exceeds 1/30 s ↓
- `joint_limit_violation_percent`: % of joint values beyond their URDF limits by more than 1e-6 rad ↓
- `*_ci95`: 95% CI half-width

## Run

```shell
B=scripts/benchmark/hand_retargeting_online
uv run $B/run_benchmark.py --methods all --gpus 0,1,2  # results.csv: DexYCB, the headline's run
uv run $B/run_benchmark.py --methods all --gpus 0,1,2,3 --csv-path $B/results_datasets.csv  # DexYCB: every capture
for d in oakink oakink2 gigahands taco arctic grab hot3d h2o ho3d hoi4d parahome hocap; do
    uv run $B/run_benchmark.py --dataset $d --max-frames 30000 --methods all --gpus 0,1,2,3 --csv-path $B/results_datasets.csv
done
```

~15 min on 3 GPUs for DexYCB, ~6 min on 4 for each other dataset; loading its clips first takes 1–4 min (HOT3D streams
~20 GB of clips). Use one worker per GPU; shared GPUs inflate timings. A run replaces its rows (same source, method,
`hand_names` and `captures`) in its CSV. `inspect_cases.py` shows keypoints, solves and missed events.
