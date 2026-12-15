# Hand Retargeting

| ![An XHand on an xArm7 replaying a captured hand motion](https://openrobokit.com/assets/docs/robokit/assets/gallery/hand_retargeting.webp) | ![Hand-object retargeting across three datasets](https://openrobokit.com/assets/docs/robokit/assets/gallery/hand_retargeting_contact.webp) |
| --- | --- |
| An XHand on an xArm7 replaying a captured hand motion. | Hand-object retargeting across three datasets. |

`robokit.helpers.hand_retargeting` maps ordered hand points to robot states. Online retargeting
solves one frame at a time. Offline retargeting steps whole clips frame by frame through the same solve, then smooths
them. Contact retargeting solves a whole trajectory. Complete programs are in
[`src/robokit/examples/optimization/hand_retargeting`](../../src/robokit/examples/optimization/hand_retargeting/).

## How Retargeting Works

```mermaid
flowchart LR
    POINTS[Ordered target points] --> ONLINE[HandRetargeterOnline]
    POINTS --> OFFLINE[HandRetargeterOffline]
    POINTS --> TRAJECTORY[HandTrajectoryRetargeter]
    ONLINE --> ONLINE_SOLVE["solve()"]
    OFFLINE --> SOLVE["solve()"]
    TRAJECTORY --> CONTACT["solve_with_contact()"]
    ONLINE_SOLVE --> STATE[Base transform and joints]
    SOLVE --> STATE
    CONTACT --> STATE
```

## Presets

Each robot preset is a module of static configs, one per workflow; use them as they are.

```python
from robokit.helpers.hand_retargeting.presets import shadow

spec = shadow.spec
online_config = shadow.online  # a frame at a time: the finger joints
offline_config = shadow.offline  # whole clips: the wrist and fingers, clear of each other where tuned so
kinematics_config = shadow.offline_kinematics  # offline without self-collision (if it has one): the fastest
object_config = shadow.offline_object_collision  # offline on the human's fingertips, out of the scene's objects
trajectory_config = shadow.trajectory  # one whole-trajectory solve
left_config = shadow.offline_left  # each config again for the left hand, where the hand has one
# docs: hide
assert object_config.target_scale == 1.0 and left_config is not offline_config
# docs: endhide
```

Order points as `spec.target_names`. The MANO layout is not assumed.

| Workflow | NumPy input | Output |
| --- | --- | --- |
| Online | `(K, 3)` or `(B, K, 3)` | `(B, 7 + Q)` |
| Offline | `(T, K, 3)` or `(B, T, K, 3)` | `(T, 7 + Q)` or `(B, T, 7 + Q)` |

`B` is batch size, `T` frame count, `K` is `len(spec.target_names)`, and `Q` actuated joints.
Each output row is the base transform `(x, y, z, qw, qx, qy, qz)` followed by the joints.

## Online Retargeting

A preset's costs are tasks in `config.terms`; change one by name:

```python
# docs: hide
from robokit.helpers.hand_retargeting.presets import shadow

# docs: endhide
from copy import deepcopy

config = deepcopy(shadow.online)
config.term("smoothness").weight = 0.1
config.term("rest").weight = 0.01
```

Offline and trajectory configs work the same way. Contact problems are presets too, where an example uses them:
xArm7 + XHand's `trajectory_contact` and `trajectory_refine`.

Online retargeting follows `__init__ → warmup → solve → reset`, one frame per `solve`; the caller owns
the loop. Each frame after the first is smoothed against the previous solution.

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.end_effectors import shadow_hand
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.hand_retargeting.presets import shadow
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    shadow_hand.URDF_PATH_RIGHT,
    load_collision_spheres=True,
    collision_spheres_path=shadow_hand.COLLISION_SPHERE_PATH_RIGHT,
)
# A three-frame synthetic hand, ordered as shadow.spec.target_names.
points = np.zeros((3, 21, 3), dtype=np.float32)
for finger in range(5):
    for joint in range(4):
        points[:, 1 + 4 * finger + joint] = [(finger - 2) * 0.025, (joint + 1) * 0.025, 0.0]
stream = [frame[None] for frame in points]
root_quat_wxyz = np.tile([1, 0, 0, 0], (3, 1)).astype(np.float32)
# docs: endhide
from robokit.helpers.hand_retargeting import HandRetargeterOnline

retargeter = HandRetargeterOnline(
    config=shadow.online,
    robot=robot,
    spec=shadow.spec,
    device=device,
)
retargeter.warmup(batch_size=1)

for points in stream:
    qpos = retargeter.solve_numpy(target_points=points)

retargeter.reset()
# docs: hide
assert qpos.shape[-1] == robot.spec.num_actuated_joints + 7
assert np.isfinite(qpos).all()
# docs: endhide
```

See [`01_online.py`](../../src/robokit/examples/optimization/hand_retargeting/01_online.py),
[`05_online_batch.py`](../../src/robokit/examples/optimization/hand_retargeting/05_online_batch.py), and
[`03_batch.py`](../../src/robokit/examples/optimization/hand_retargeting/03_batch.py).

### Wrist Tracking

Pass an `offline` preset to `HandRetargeterOnline` to track the wrist pose and finger joints together, a frame at a
time. Floating hands take world points and the wrist rotation, and return the base transform in the world frame:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.end_effectors import shadow_hand
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.hand_retargeting.presets import shadow
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    shadow_hand.URDF_PATH_RIGHT,
    load_collision_spheres=True,
    collision_spheres_path=shadow_hand.COLLISION_SPHERE_PATH_RIGHT,
)
# A three-frame synthetic hand, ordered as shadow.spec.target_names.
points = np.zeros((3, 21, 3), dtype=np.float32)
for finger in range(5):
    for joint in range(4):
        points[:, 1 + 4 * finger + joint] = [(finger - 2) * 0.025, (joint + 1) * 0.025, 0.0]
stream = [frame[None] for frame in points]
root_quat_wxyz = np.tile([1, 0, 0, 0], (3, 1)).astype(np.float32)
# docs: endhide
from robokit.helpers.hand_retargeting import HandRetargeterOnline

retargeter = HandRetargeterOnline(shadow.offline, robot, shadow.spec, device=device)
retargeter.warmup(batch_size=1)
for points, quat in zip(stream, root_quat_wxyz):
    qpos = retargeter.solve_numpy(points, root_quat_wxyz=quat[None])
retargeter.reset()
# docs: hide
assert qpos.shape[-1] == robot.spec.num_actuated_joints + 7
assert np.isfinite(qpos).all()
# docs: endhide
```

Wrist presets set `reference_origin="wrist"`; the default is `"world"`. Inputs and outputs stay
in world coordinates either way, including `init_state` and `compute_costs(state)`. Fixed-base arm
rigs take points and states in the robot base frame.

## Offline Retargeting

`HandRetargeterOffline` runs the online solve over whole clips, frame by frame, each frame starting from the previous
one's solution, as the humanoid one does:

- A clip is cut into windows of `config.window` frames, and all windows of all clips step at once.
- Each window starts `config.context` frames early, at its first frame's wrist pose, and cross-fades into the previous
  window. Then `config.sigma` Gaussian-smooths each clip.
- Every step of every window replays as one CUDA graph; stitching and smoothing run on the GPU.
- Every floating hand's `offline` takes one LM step a frame, always accepted (`lm_lambda=0.03`), after
  `config.start_iters` (10) steps converge each window's first frame. Against each hand's online solve a frame (3,000
  GigaHands clips):
  - Without self-collision it fits as closely, at 3.4M to 8.2M frames/s on an RTX A5000 (before, 47k to 1.3M).
  - Inspire opens less often (95% to 81% of the human's open hands; with self-collision, 61% to 35%).
  - With self-collision, XHand pinches less often (83% to 64%) and Sharpa's fingertips fit 0.53 cm against 0.44 cm.
  - The xArm7 rigs keep their online solve a frame: one step left their wrists 5.4 to 13.5 cm off, against 2.2 to
    3.5 cm (16 DexYCB captures).

`offline` presets are the `online` objective (scaled link vectors, pinches) plus the wrist pose and the fingertips.
Allegro, Inspire, Sharpa, XHand and xArm7 + MANO also keep their fingers apart (self-collision). The fingertips are
scaled about the wrist by `target_scale`, as the vectors are.

- `offline_kinematics` drops the self-collision, for speed (elsewhere it equals `offline`).
- `offline_object_collision` tracks the human's own fingertips (`target_scale=1.0`), the palm following.
  - It keeps the fingers and palm out of the retargeter's `scene`; with no scene, that term sits out.
  - It latches no pinch, which would close the fingers through a thin object.

On thirteen hand datasets (Shadow, 287 clips, 70,864 frames, scored as in the online benchmark):

- One step a frame fits as closely as ten: fingertips 0.78 cm, pinch 99%, open 92%, joint acceleration 1.4 against
  2.0.
- Whole-trajectory optimization of the same objective fit 1.58 cm against 0.70 cm per frame, and pinched 48% against
  99%. It trades tracking for smoothness that smoothing the per-frame solution gets for free.
- It retargets 1M DexYCB frames at 5.1M frames/s on an RTX A6000 (6.6M on an RTX 4090). The humanoid's LAFAN1 rate on
  an RTX 4090 is 5.5M.

`solve_numpy()` warms up for its input shape. The Warp API needs
`warmup(batch_size=B, num_frames=T)` before `solve()`; `set_valid_lengths()` masks padding.

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.end_effectors import shadow_hand
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.hand_retargeting.presets import shadow
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    shadow_hand.URDF_PATH_RIGHT,
    load_collision_spheres=True,
    collision_spheres_path=shadow_hand.COLLISION_SPHERE_PATH_RIGHT,
)
# A three-frame synthetic hand, ordered as shadow.spec.target_names.
points = np.zeros((3, 21, 3), dtype=np.float32)
for finger in range(5):
    for joint in range(4):
        points[:, 1 + 4 * finger + joint] = [(finger - 2) * 0.025, (joint + 1) * 0.025, 0.0]
stream = [frame[None] for frame in points]
root_quat_wxyz = np.tile([1, 0, 0, 0], (3, 1)).astype(np.float32)
# docs: endhide
from robokit.helpers.hand_retargeting import HandRetargeterOffline

retargeter = HandRetargeterOffline(
    config=shadow.offline,
    robot=robot,
    spec=shadow.spec,
    device=device,
)
qpos = retargeter.solve_numpy(
    target_points=points,
    root_quat_wxyz=root_quat_wxyz,
)
# docs: hide
assert qpos.shape == (3, robot.spec.num_actuated_joints + 7)
assert np.isfinite(qpos).all()
# docs: endhide
```

Pass `root_quat_wxyz` when a term reads the root pose; the presets' `root_rotation` task does. A world-frame scene
(a `HandContext.SCENE` task) needs `reference_origin="world"`. With a moving object, pass its poses (`T_world_object`),
as [`01_oakink.py`](../../src/robokit/examples/optimization/sim_mpc/01_oakink.py) does: each frame is solved in its
frame, where the scene's mesh stands still. `solve_clips()` takes
clips of any lengths at once ([`03_batch.py`](../../src/robokit/examples/optimization/hand_retargeting/03_batch.py)),
each with its own object poses and scene (`scene_indices`).

See [`02_offline.py`](../../src/robokit/examples/optimization/hand_retargeting/02_offline.py) and
[`04_arm.py`](../../src/robokit/examples/optimization/hand_retargeting/04_arm.py).

## Datasets

Each of fifteen hand-object datasets is its own module in `robokit.assets.datasets`, read from its own release
and fetched on first use. Its `clip_names()` lists its clips, and `hands, objects = load_clip(clip, side="right")`
returns the hands: `"right"`, `"left"`, or `"both"` on one timeline. `hands[side]["keypoints"]` holds world MANO-21
keypoints (manopth order) at 30 fps, and `hands[side]["q_wxyz_world_wrist"]` the wrist's rotation. `"both"` returns
the hands a clip has. With `objects=True`, `objects` holds each object's mesh (metres) and world pose per frame;
`robokit.assets.datasets.fill_tracks` fills the frames it leaves untracked. MANO comes from
[your local copy](assets.md#user-provided-body-models).

[`08_datasets.py`](../../src/robokit/examples/optimization/hand_retargeting/08_datasets.py) retargets a dataset's
windows onto any hand (`--hand`) at once:

- `kinematic`: a window is the dataset's own segment where it has them, else the whole clip, at most `--seconds`
  (20 s, as DexRetargetBench's DexterHand cases). OakInk2's are its program stages (`<clip>__stNN`), H2O's its
  labeled actions, HOI4D's its action cycles (reach to stop); DexterHand's clips are its action sequences.
  - A window whose objects all stay within 5 cm and 30 deg of their start is skipped: left alone, it would pass.
  - Each hand is kept out of every object (`offline_object_collision`): each frame
    reads its own scene, every object at its pose then (`solve_clips(scene_indices=...)`, one index per frame).
    `--side both` retargets both. Allegro and Inspire retarget on SPIDER's MJCFs (`DEX_MJCF_RIGHT`,
    `presets.spider_<hand>`).
- `view`: the saved windows played back, the human over the hand.
- `physics`: SimMPC tracks the hands and every object of the saved windows (`tasks.dex.hoi_tracking`). It runs on
  the hand's physics MJCFs (`end_effectors.physics_spec`), its base angles the retarget's rotation as Euler angles. The dataset's `TABLE` puts a
  floor; its `articulation` joins articulated objects' parts (ARCTIC, OakInk2). `--shard k n` runs every n-th window.

- Files: [`openrobokit/retargeting`](https://huggingface.co/datasets/openrobokit/retargeting)'s shards, as released;
  ARCTIC, GRAB and HO-3D from third parties' HF copies (ARCTIC's gated), checked against the releases, else their own sites.

| Dataset | Release | MANO convention |
| --- | --- | --- |
| DexYCB | its pose labels and YCB-Video models in robokit's HF repo | camera-frame PCA poses |
| OakInk2 | `kelvin34501/OakInk-v2`'s `anno_preview` pickles (torch tensors: needs a `pt-*` extra) | manotorch quaternions, flat mean, wrist at `tsl`; 120 fps |
| OakInk v1 | OakInk-Image's `anno_v2.1.zip`, camera 0's `general_info` | manotorch quaternions, flat mean, wrist at `hand_tsl` |
| GigaHands | `freddie007/GigaHands`'s `hand_poses/<session>.tar.gz`; objects (3,240 clips): `object_poses` keyframes, slerped, and `object_meta` meshes | EasyMocap: rotated by `Rh`, moved by `Th` |
| TACO | `leolyliu/TACO`'s `Hand_Poses.zip`, each clip's members read by range (torch tensors); objects: `Object_Poses.zip` and `Object_Models.zip`, the same way | manopth: axis-angles, flat mean, wrist at `hand_trans` |
| ARCTIC | MPI's `raw_seqs.zip` and `meta.zip`: `play0718/egoCDT`'s gated HF copy, else MPI (`ARCTIC_USERNAME`); objects as base and lid | smplx layer |
| GRAB | its ten subjects' sequences, hand and object meshes: `liujiting/grab`'s HF copy, else MPI (`GRAB_USERNAME`) | smplx layer, flat mean, each subject's template mesh; 120 fps |
| HOT3D | `bop-benchmark/hot3d`'s `train_aria` clips, JSONs only; `object_models_eval` meshes | smplx layer, 15 PCA coefficients |
| H2O | the pose release (doi:10.3929/ethz-b-000685070) | manopth, flat mean; head-camera frame, `cam_pose` to the world |
| HO-3D v3 | the train annotations of its zip, read by range (`jhoonjwa/ho3d_full`'s HF copy, else OneDrive); DexYCB's copy of its YCB-Video models | manopth, flat mean; camera frame; frame rate unstated (30 fps) |
| HOI4D | `HOI4D_Hand_pose.zip` | manopth, flat mean; camera frame; 15 fps, interpolated to 30 |
| ParaHome | the release's `seq.zip` | mocap joint positions, no MANO: the wrist's frame fits MANO's flat palm |
| HO-Cap | its `poses.zip` and `calibration.zip`; `models.zip` and each `meta.yaml` for objects | manopth, 45 PCA coefficients about the mean hand; world frame |
| HRDexDB | the [official release](https://huggingface.co/datasets/HRDexDB/HRDexDB)'s human episodes as `<object>/<episode>`, with paired object meshes and tracks | fitted MANO-21 joints and wrist rotations in the dataset viewer's base frame |

## Contact and Collision

`HandTrajectoryRetargeter` solves a whole trajectory at once, for contact retargeting and refinement. Contact solves
take one contact point and mask per `spec.contact_target_names` entry. xArm7 + XHand's `trajectory_contact` tracks
them; its `trajectory_refine` keeps the result near `init_state`.

Stepping its objective frame by frame, each frame after its two solved ones, does not replace it. On DexYCB tracking
(Shadow, 501 captures), stepping matched its fingertip error and smoothness only with a 12-frame lookahead, at 17×
its time. On example 07's contacts (50 captures), stepping fit closer (fingertips 1.75 against 2.30 cm, contact gap
6.0 against 10.4 mm) at 1.6× its time.

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.end_effectors import shadow_hand
from robokit.helpers.hand_retargeting import HandRetargeterOffline
from robokit.helpers.hand_retargeting.presets import shadow
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    shadow_hand.URDF_PATH_RIGHT,
    load_collision_spheres=True,
    collision_spheres_path=shadow_hand.COLLISION_SPHERE_PATH_RIGHT,
)
# A three-frame synthetic hand, ordered as shadow.spec.target_names.
points = np.zeros((3, 21, 3), dtype=np.float32)
for finger in range(5):
    for joint in range(4):
        points[:, 1 + 4 * finger + joint] = [(finger - 2) * 0.025, (joint + 1) * 0.025, 0.0]
stream = [frame[None] for frame in points]
root_quat_wxyz = np.tile([1, 0, 0, 0], (3, 1)).astype(np.float32)
from robokit.geom import WarpScene

scene = WarpScene(1, device).add("plane")
contact_points = points[:, [4, 8, 12, 16, 20]].copy()
contact_mask = np.zeros((3, 5), dtype=bool)
local_contact_points = np.zeros((3, 5, 3), dtype=np.float32)
init_state = None
from robokit.assets.robots.assembly import xarm7_xhand as xarm7_xhand_asset

robot = Robot.load(str(xarm7_xhand_asset.URDF_PATH))
# docs: endhide
from robokit.helpers.hand_retargeting import HandTrajectoryRetargeter
from robokit.helpers.hand_retargeting.presets import xarm7_xhand

retargeter = HandTrajectoryRetargeter(
    config=xarm7_xhand.trajectory_contact,
    robot=robot,
    spec=xarm7_xhand.spec,
    scene=scene,
    device=device,
)
qpos = retargeter.solve_with_contact_numpy(
    target_points=points,
    contact_points=contact_points,
    contact_mask=contact_mask,
    init_state=init_state,
    local_contact_points=local_contact_points,
)
# docs: hide
assert qpos.shape == (3, robot.spec.num_actuated_joints + 7)
assert np.isfinite(qpos).all()
# docs: endhide
```

Pass `init_state` to start from a trajectory; the refinement keeps the result near it. `solve_object_contact(direct,
refine, keypoints, T_world_object, T_world_base)` runs both passes for a fixed-base hand around a moving object: the
fingertips' contacts found on its mesh and tracked, then refined in its frame.

Pass a `WarpScene` for scene collision; `config.term("collision").weight` sets its cost. Self-collision
uses the robot's collision spheres and the skip pairs from `Robot.load(self_collision_ignore_path=...)`.

See [`06_contact.py`](../../src/robokit/examples/optimization/hand_retargeting/06_contact.py).
[`07_batch_contact.py`](../../src/robokit/examples/optimization/hand_retargeting/07_batch_contact.py) retargets
every right-hand DexYCB capture and writes one NPZ per capture:
`uv run src/robokit/examples/optimization/hand_retargeting/07_batch_contact.py --output-dir PATH`.
