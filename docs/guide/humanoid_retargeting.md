# Humanoid Retargeting

| ![Two-feet jump retargeted to a G1 humanoid](https://openrobokit.com/assets/docs/robokit/assets/gallery/humanoid_retargeting.webp) | ![A cha-cha dance retargeted to a G1 humanoid](https://openrobokit.com/assets/docs/robokit/assets/gallery/humanoid_retargeting_h1_2.webp) |
| --- | --- |
| Two-feet jump retargeted to a G1 humanoid. | A cha-cha dance retargeted to a G1 humanoid. |

`robokit.helpers.humanoid_retargeting` maps human motion onto a floating-base humanoid. Online
retargeting solves one frame at a time. Offline retargeting steps whole clips frame by frame;
trajectory retargeting solves each clip at once.

The snippets assume `robot`, `device`, `motion`, and `human_heights` exist. Complete examples are in
[`src/robokit/examples/optimization/humanoid_retargeting`](../../src/robokit/examples/optimization/humanoid_retargeting/).

## How Retargeting Works

Each solve scales human joint transforms to robot-link targets by the robot-to-human height
ratio. It then optimizes the floating base and joints and returns the best state.

```mermaid
flowchart TD
    INPUT[Input<br/><br/>Human joint transforms<br/>Optional human heights]

    subgraph SOLVING[Solving]
        direction TB
        MAP[1. Scale to robot link targets]
        OPT[2. Optimize base and joints]
        PACK[3. Pack the best state]
        MAP --> OPT --> PACK
    end

    OUT[Return base pose and joint positions]

    INPUT --> MAP
    PACK --> OUT
```

Poses are 7D `(x, y, z, qw, qx, qy, qz)`. The joint axis follows `retargeter.human_joint_names`.

| Workflow | NumPy input | Output |
| --- | --- | --- |
| Online | `(B, J, 7)` per frame | `(B, 7 + Q)` |
| Offline | `(B, T, J, 7)` | `(B, T, 7 + Q)` |
| Trajectory | `(B, T, J, 7)` | `(B, T, 7 + Q)` |

`B` is batch size, `T` frame count, `J` human joints, and `Q` robot joints. Each output row is the
base pose followed by joint positions. `human_heights` has shape `(B,)`. Omit it to use the
preset's assumed height.

## Presets

A preset is a `HumanoidRetargeterOfflineConfig`: a robot, its links and the default terms. Each robot module in
`presets` has four: `<robot>_smplx` and `<robot>_soma`, one per human skeleton, and each one's `_sc` variant,
which also keeps the robot clear of itself. Ten robots (`g1`, `h1`, `h1_2`, `t1`, `k1`, `toddy`, `pm01`, `bhl`,
`adam_lite`, `gr3`) also have `<robot>_lafan1` and its `_sc`, for LAFAN1's raw BVH joints; only the G1's is tuned on
LAFAN1. Another skeleton is one `replace`: `dataclasses.replace(g1_smplx, skeleton=LAFAN1_SKELETON)`.

```python
# docs: hide
# xdoctest: +SKIP
# docs: endhide
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_soma

retargeter = HumanoidRetargeterOffline(g1_soma)  # SOMA's raw BVH joints onto the G1
```

Presets exist for:

- the G1, H1, H1-2, T1, K1, ToddlerBot, PM01, BHL, Adam Lite, Talos, GR3 and Tienkung Lite (`tienkung_lite`);
- without `_sc` (no collision spheres): the Fourier N1, HighTorque Hi, Kuavo S45, TienKung 2 Lite (`tienkung`),
  Unitree H2, AgiBot X2 and A3, Apptronik Apollo and Booster T2.

`g1.py` also holds `g1_smplx_online` (frame by frame; `_floor`, `_sc` on a floor), `g1_lafan1_trajectory` and the
contact-aware `g1_interaction` and `g1_climb`.

A preset names only its robot's link per body part (`G1_LINKS`), the skeleton (`skeletons.py`) its joints and T-pose.
At load, each link tracks its joint's rotation and, at its pivot, position: one weight each, offsets from the robot
posed as the T-pose. On the multi-embodiment benchmark's 20 robots, mean MPJPE and bone direction error beat every
baseline's.

Any other humanoid needs only its links:

```python
# docs: hide
# xdoctest: +SKIP
# docs: endhide
from robokit.assets.robots.humanoids import booster_t1
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON

parts = {"hip": "hip_yaw", "knee": "knee_pitch", "ankle": "ankle_roll", "elbow": "elbow_yaw", "wrist": "wrist_roll"}
parts["shoulder"] = "elbow_pitch"  # the upper arm
links = {"pelvis": "waist_yaw_link", "spine3": "trunk"}
links.update({f"{s}_{j}": f"{s}_{p}_link" for s in ("left", "right") for j, p in parts.items()})
config = HumanoidRetargeterOfflineConfig(urdf_path=str(booster_t1.URDF_PATH), links=links, skeleton=SOMA_SKELETON)
```

Derive a variant with `dataclasses.replace(...)`; do not mutate a preset. Costs are terms in `config.terms`.
Some term weights take a dict keyed by body part or link name.

## Online Retargeting

Online retargeting follows `__init__ → warmup → solve → reset`. Its config takes the same `links` as a preset.
`g1_smplx_online` weights the ankles' positions 300 (the rest 200) and `smoothness` 12. The caller owns the frame loop:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online

device = "cuda:0" if wp.is_cuda_available() else "cpu"
config = g1_smplx_online
robot = config.load_robot()
human_heights = np.array([config.human_height_assumption], dtype=np.float32)
motion = np.zeros((3, len(config.human_joint_names), 7), dtype=np.float32)
motion[..., 3] = 1.0
motion[..., 2] = np.linspace(0.2, 1.6, motion.shape[1])
motion[..., 0] = 0.05 * np.sin(np.arange(motion.shape[1]))
# docs: endhide
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online

retargeter = HumanoidRetargeterOnline(g1_smplx_online, robot=robot, device=device)
retargeter.warmup(batch_size=1)

for T_world_human in motion:  # one (J, 7) frame per iteration
    qpos = retargeter.solve_numpy(T_world_human[None], human_heights)[0]

retargeter.reset()
# docs: hide
assert qpos.shape == (7 + robot.spec.num_actuated_joints,)
assert np.isfinite(qpos).all()
# docs: endhide
```

Omit `robot` to load it from the config. The first solve captures the CUDA graph. Before a timed
loop, run one throwaway solve and call `reset()`. `solve()` is the Warp API.

Call `reset()` between clips. `reset(T_world_base=...)` also seeds the floating base. Use it when
the first frame is far from the origin; see
[`07_terrain.py`](../../src/robokit/examples/optimization/humanoid_retargeting/07_terrain.py).

See [`01_online.py`](../../src/robokit/examples/optimization/humanoid_retargeting/01_online.py).

### Online Batches

Call `warmup(batch_size=B)` and pass one `(B, J, 7)` frame per iteration. Streams advance in
lockstep. Repeat the last frame of shorter streams. The batch size is fixed after `warmup`; create
a new retargeter to change it.

See [`05_online_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/05_online_batch.py).

## Collision Avoidance

Weight the `collision` term and pass your own `WarpScene`:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online

device = "cuda:0" if wp.is_cuda_available() else "cpu"
config = g1_smplx_online
robot = config.load_robot()
human_heights = np.array([config.human_height_assumption], dtype=np.float32)
motion = np.zeros((3, len(config.human_joint_names), 7), dtype=np.float32)
motion[..., 3] = 1.0
motion[..., 2] = np.linspace(0.2, 1.6, motion.shape[1])
motion[..., 0] = 0.05 * np.sin(np.arange(motion.shape[1]))
# docs: endhide
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online_floor

config = g1_smplx_online_floor  # g1_smplx_online, its collision term on (g1_smplx_online_sc: also self-collision)
scene = WarpScene(1, device).add("plane")
retargeter = HumanoidRetargeterOnline(config, scene=scene, device=device)
# docs: hide
retargeter.warmup(batch_size=1)
assert retargeter.config.term("collision").weight == 1000.0
# docs: endhide
```

The `collision` term needs a scene. The `self_collision` term does not. Both need robot collision
spheres; a robot loaded from a config with `collision_spheres_path` has them. Move obstacles with `scene.update(i, ...)`. The
scene layout is fixed after `warmup`.

See [`02_collision.py`](../../src/robokit/examples/optimization/humanoid_retargeting/02_collision.py) and
[`03_self_collision.py`](../../src/robokit/examples/optimization/humanoid_retargeting/03_self_collision.py).

## Contact-aware Retargeting

Contact-aware retargeting keeps the human joints' layout relative to points on a moving object.
It needs an interaction config such as `g1_interaction`, a scene with the object as its only mesh, and
`batch_size=1`. Set the first target before `warmup`. Update it before each solve:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import trimesh
import warp as wp
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline

device = "cuda:0" if wp.is_cuda_available() else "cpu"
mesh = trimesh.creation.box((0.1, 0.1, 0.1))
scene = WarpScene(1, device).add("mesh", [mesh])
object_points = mesh.vertices.astype(np.float32)
T_world_object_vec7 = np.tile([0, 0, 0, 1, 0, 0, 0], (3, 1)).astype(np.float32)
# docs: endhide
from robokit.helpers.humanoid_retargeting import build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_interaction

# docs: hide
motion = np.zeros((3, len(g1_interaction.human_joint_names), 7), dtype=np.float32)
motion[..., 3] = 1.0
motion[..., :3] = np.random.default_rng(0).uniform([-0.2, -0.2, 0.2], [0.2, 0.2, 1.6], (3, motion.shape[1], 3))
human_points = motion[..., :3].copy()
# docs: endhide
retargeter = HumanoidRetargeterOnline(g1_interaction, robot=g1_interaction.load_robot(), scene=scene, device=device)
retargeter.interaction_task.set_frame(
    *build_interaction_mesh_frame(human_points[0], object_points, T_world_object_vec7[0])
)
retargeter.warmup(batch_size=1)

for i, T_world_human in enumerate(motion):
    retargeter.interaction_task.set_frame(
        *build_interaction_mesh_frame(human_points[i], object_points, T_world_object_vec7[i])
    )
    qpos = retargeter.solve_numpy(T_world_human[None])[0]
# docs: hide
assert np.isfinite(qpos).all()
# docs: endhide
```

Move the scene object with `scene.update(0, poses=...)`. Move the interaction target with
`set_frame(...)`. The first target fixes the vertex count. `solve_interaction_numpy(T_world_human, points,
T_world_object)` runs that loop over a whole clip, the base first facing the object's points.

See [`06_contact.py`](../../src/robokit/examples/optimization/humanoid_retargeting/06_contact.py).

## Offline Retargeting

Offline retargeting steps each frame from the previous one, as online does, with every clip cut
into windows solved at once. Pass one offline config, such as a preset:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx

device = "cuda:0" if wp.is_cuda_available() else "cpu"
config = g1_smplx
robot = config.load_robot()
human_heights = np.array([config.human_height_assumption], dtype=np.float32)
motion = np.zeros((3, len(config.human_joint_names), 7), dtype=np.float32)
motion[..., 3] = 1.0
motion[..., 2] = np.linspace(0.2, 1.6, motion.shape[1])
motion[..., 0] = 0.05 * np.sin(np.arange(motion.shape[1]))
# docs: endhide
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx

retargeter = HumanoidRetargeterOffline(g1_smplx, device=device)
qpos = retargeter.solve_numpy(motion[None], human_heights=human_heights)[0]  # (T, 7 + Q)
# docs: hide
assert qpos.shape == (3, 7 + robot.spec.num_actuated_joints)
assert np.isfinite(qpos).all()
# docs: endhide
```

Each window starts `context` frames early from the robot's midrange and cross-fades into the previous
window; `frame_iters` sets the solver iterations a frame after that start. The solution is smoothed (`sigma`) and
clamped. While a `foot_links` target is down, the foot sits on the floor where it landed.

Its terms are per-frame, like the online ones. `_sc` presets weight `self_collision`, which skips the link pairs in
the robot's ignore list (`self_collision_ignore_path`), whose spheres overlap at rest.

- `floor` (`FloorCost`) holds every link's mesh hull 1 cm over the floor, a row for each of the 4 deepest bodies.
  `g1_smplx_online` holds them 1 cm over.
- `solve_numpy(...)` warms up for its input shape and returns a copy.
- The Warp path needs `warmup(batch_size=B, num_frames=T, valid_lengths)` before `solve(..., out=)`, which writes into
  a reused buffer.

See [`04_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/04_batch.py).

### Batch Clips

`pad_clips` pads shorter clips by repeating their last frame and returns the real lengths; padding gets no
windows, so it costs no solve time:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOffline
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx

device = "cuda:0" if wp.is_cuda_available() else "cpu"
config = g1_smplx
robot = config.load_robot()
human_heights = np.array([config.human_height_assumption], dtype=np.float32)
motion = np.zeros((3, len(config.human_joint_names), 7), dtype=np.float32)
motion[..., 3] = 1.0
motion[..., 2] = np.linspace(0.2, 1.6, motion.shape[1])
motion[..., 0] = 0.05 * np.sin(np.arange(motion.shape[1]))

retargeter = HumanoidRetargeterOffline(config, device=device)
motions = [motion, np.concatenate([motion, motion[-1:]])]
human_heights = np.repeat(human_heights, len(motions))
# docs: endhide
from robokit.utils.padding_utils import pad_clips, unpad

padded, lengths = pad_clips(motions)
qpos = retargeter.solve_numpy(padded, valid_lengths=lengths, human_heights=human_heights)
first_clip = unpad(qpos, lengths)[0]
# docs: hide
assert first_clip.shape[0] == len(motions[0])
assert np.isfinite(qpos).all()
# docs: endhide
```

[`04_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/04_batch.py) retargets all 77 LAFAN1 clips this way,
through the Warp API, with `g1_lafan1`.

### Whole-trajectory Solve

`HumanoidTrajectoryRetargeter` takes the same inputs and a `HumanoidTrajectoryConfig`: the same robot fields, with
trajectory terms (`TrajectoryCost` wraps a per-frame one). It runs one LM solve over every frame of every clip, seeded
by per-frame IK, then the same joint clamp; its `floor` term is the stepping one's. `04_batch.py
--trajectory` runs `g1_lafan1_trajectory`, its defaults on `G1_LINKS` and `LAFAN1_SKELETON`, on the first 8 clips.

It is much slower than stepping, and its memory grows with the padded clip length. Use it for terms that must see the whole clip at once; stepping is the default.

### Datasets

[`10_datasets.py`](../../src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py) `solve` retargets a
dataset's clips from [`robokit.assets.datasets`](assets.md#datasets) (LAFAN1, 100STYLE, AIST++, OMOMO, AMASS's SFU
subset or BONES-SEED) onto any robot's preset (`--robot`) in one batch. It prints the frames per second and mean
`compute_metrics_numpy` scores and saves each clip; `render` draws them as mp4s. `--clips '*_subject5'` prints the offline G1
benchmark's numbers.

Each dataset's module lists its clips (`clip_names`) and loads one for a retargeter (`load_clip`). LAFAN1's raw BVH
joints take `<robot>_lafan1` (10 robots), BONES-SEED's SOMA joints `<robot>_soma`, the others `<robot>_smplx`;
`--mode self_collision` takes the `_sc` presets. The offline G1 benchmark makes the same calls on LAFAN1, with the same
results.

| Dataset | Format | Loader |
| --- | --- | --- |
| LAFAN1 | BVH | `load_bvh_motion(path, names)` |
| 100STYLE | BVH | `load_bvh_motion(path, names, name_map=STYLE100_TO_SMPLX_MAP)` |
| AIST++ | SMPL pickles, Y-up | `load_smplx_file(arrays, model="smplh", y_up=True)` |
| OMOMO | SMPL-X joblib pickles | `load_smplx_file(arrays)` |
| AMASS | SMPL+H NPZs | `load_smplx_file(path, model="smplh")` |
| BONES-SEED | BVH (SOMA) | `load_bvh_motion(path, names)` |

AIST++ and AMASS need the [SMPL+H body models](assets.md#user-provided-body-models), OMOMO the SMPL-X ones.
