# Motion Planning

| ![Planning around a shelf](https://openrobokit.com/assets/docs/robokit/assets/gallery/motion_plan.webp) | ![A G1 humanoid squatting and reaching around a raised box](https://openrobokit.com/assets/docs/robokit/assets/gallery/motion_plan_humanoid.webp) |
| --- | --- |
| Planning around a shelf. | A humanoid reaching around a box while balancing. |

`robokit.helpers.motion_plan` plans a collision-free joint trajectory from a start state to
a goal pose or joint state. `SegmentMotionPlanner` plans one move, start to goal; a batch solves
several at once, and a loop replans while the robot moves. `SequenceMotionPlanner` plans one
trajectory through waypoints, each segment with its own options.

The snippets assume `robot`, `scene`, `device`, and `start_q` are defined. Runnable examples and
visualizations are in [`src/robokit/examples/optimization/motion_plan`](../../src/robokit/examples/optimization/motion_plan/).

## How Planning Works

`SegmentMotionPlanner.solve` runs four steps:

1. For a pose goal, `IK` finds goal joint states. A joint goal skips IK.
2. The planner samples initial trajectories from the start to those goals.
3. `GradientTrajectoryOptimizer` or `MppiTrajectoryOptimizer`, as the config's stages say, refines
   them for the goal, collisions, joint limits, and smoothness.
4. It retimes the trajectory, if the config sets `retime`.

The trajectory candidate count must be divisible by the IK goal count.

```mermaid
flowchart TD
    MP[SegmentMotionPlanner.solve]
    IK[IKSolver]
    SAMPLE[Sample initial trajectories]
    OPT[GradientTrajectoryOptimizer<br/>or<br/>MppiTrajectoryOptimizer]
    RETIME[Optional retime]
    RESULT[Return trajectory]

    MP -->|goal pose| IK
    IK --> SAMPLE
    MP -->|goal joint state| SAMPLE
    SAMPLE --> OPT
    OPT --> RETIME
    RETIME --> RESULT
```

The presets differ only in their configs. `pose_lbfgs` and `pose_lm` plan a whole move and retime
it. `pose_lbfgs_fast`, `pose_lm_fast` and `pose_mppi` plan a short horizon fast enough to replan
every control step (see [Replanning](#replanning)).

## Basic Example

Plan to a hand pose past a box, then sample the plan at 50 Hz:

```python
# docs: hide
# xdoctest: +SKIP
# docs: endhide
import numpy as np
import warp as wp
from robokit.assets.robots.arms import franka_panda
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    franka_panda.URDF_PATH, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH
)

# A box with half extents (0.04, 0.25, 0.2) m standing in front of the arm.
T_world_box = np.eye(4, dtype=np.float32)[None]
T_world_box[0, :3, 3] = (0.45, 0.0, 0.2)
scene = WarpScene(1, device).add("box", [[0.04, 0.25, 0.2]], poses=wp.array(T_world_box, dtype=wp.mat44, device=device))
planner = SegmentMotionPlanner(presets.pose_lbfgs, robot, "panda_hand", scene=scene, device=device)

start_q = robot.spec.midrange_q.astype(np.float32)
T_world_goal = np.array([0.45, 0.35, 0.25, 0.0, 1.0, 0.0, 0.0], np.float32)  # x, y, z, qw, qx, qy, qz
result = planner.solve_numpy(start_q, T_world_target=T_world_goal)

q_traj = result.q_traj[0]  # planned joint trajectory, (frames, dofs)
motion_time = result.motion_time[0]  # seconds, at the robot's velocity, acceleration and jerk limits
q_control = result.interpolate(0.02)[0]  # one joint sample every 0.02 s, (samples, dofs)
# docs: hide
assert np.isfinite(q_control).all() and motion_time > 0
# docs: endhide
```

The scene layout and batch size are fixed once the planner allocates its buffers. Move obstacles
with `box.update(...)`; build a new planner only when the layout or batch size changes.

## Goals

`solve()` takes Warp arrays; `solve_numpy()` and `solve_torch()` wrap it. Each takes the start joints
and a goal: `T_world_target`, 7D poses or 4x4 matrices (one per target link, or a dict
`{link_name: T_world_target}`), or `target_q`, joints. Inputs may have a leading batch dimension;
see [Batch Planning](#batch-planning).

### Joint Goals

A joint goal skips goal IK. Use a joint preset:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.arms import franka_panda
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    franka_panda.URDF_PATH, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH
)
start_q = robot.spec.midrange_q.astype(np.float32)
target_q = start_q.copy()
target_q[0] += 0.5
# docs: endhide
planner = SegmentMotionPlanner(presets.joint_lbfgs, robot, "panda_hand", device=device)
result = planner.solve_numpy(start_q, target_q=target_q)
# docs: hide
assert np.isfinite(result.q_traj).all()
# docs: endhide
```

### Waypoints

`SequenceMotionPlanner` plans from a start through a list of `Segment`s, one after another. Each goal is
a joint array or a dict `{link_name: T_world_target}`; links a dict leaves out are free while it moves:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robokit.assets.robots.arms import franka_panda
from robokit.helpers.motion_plan import Segment, SequenceMotionPlanner, presets
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
robot = Robot.load(
    franka_panda.URDF_PATH, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH
)
start_q = robot.spec.midrange_q.astype(np.float32)
target_q = start_q.copy()
target_q[0] += 0.5
# docs: endhide
planner = SequenceMotionPlanner(presets.joint_lbfgs, robot, "panda_hand", device=device)
T_world_mid = np.array([0.5, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0], np.float32)
result = planner.solve_numpy(start_q, [Segment({"panda_hand": T_world_mid}, "mid"), Segment(target_q, "goal")])
q_mid = result.q_traj[:, result.segment_frames["mid"][1]]
# docs: hide
assert np.isfinite(result.q_traj).all()
# docs: endhide
```

The planner then:

1. Solves IK for each pose waypoint, seeded from its neighbors.
2. Optimizes one trajectory with every waypoint locked on a frame; the robot passes through without stopping.
3. Gives each segment frames by the time it needs (`resplit_waypoints=False` splits them evenly).
4. Retimes the whole trajectory.

`segment_frames` gives each segment's first and last frame. Pose goals name the planner's target links;
`planner.ik` solves their IK alone. [`10_waypoints.py`](../../src/robokit/examples/optimization/motion_plan/10_waypoints.py) compares one global
optimization with chained segment solves, and [`12_interpolated_waypoints.py`](../../src/robokit/examples/optimization/motion_plan/12_interpolated_waypoints.py)
shows resplitting.

Each `Segment` also takes:

- `path="joints"` keeps it on the straight joint-space line; `path="line"` keeps its links on straight
  Cartesian lines, e.g. a grasp approach.
- `collide=False` ignores the scene while it moves, e.g. the last centimeters of a grasp.
- `duration` fixes its time in seconds; segments without one are retimed. The durations must fit in
  `num_timesteps`.
- `hold` keeps the robot still that many seconds at the goal while `joints` move, e.g. a gripper closing:
  `Segment(grasp, hold=1.5, joints={"panda_finger_joint1": 0.0})`.
- `carry` is an `AttachedObject` its links carry (`max_attached_spheres` reserves its spheres), and
  `rigid=True` holds its links' relative poses (`max_fixed_relative_poses`), e.g. two hands carrying one object.

To plan for some joints only, such as one arm of a bimanual robot, call `set_active_joint_mask` before
the first solve.

### Straight Paths

`track` moves the target links along straight lines to their goals, translation lerped and rotation slerped
(`se3_interpolate_func`). It solves goal IK at each of the plan's `num_timesteps` frames from the one before, then
retimes. It needs no collision spheres: there is no trajectory optimization or collision check between frames.
`success` is False where a frame misses its pose or a joint moves more than `max_joint_step` between frames, which
means the arm changed posture:

```python
# docs: hide
import numpy as np
from robot_descriptions.loaders.yourdfpy import load_robot_description
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.robo import Robot

robot = Robot.load(load_robot_description("panda_description"))
start_q = robot.spec.midrange_q.astype(np.float32)
# docs: endhide
planner = SegmentMotionPlanner(presets.pose_lbfgs, robot, "panda_hand", device="cpu")
T_world_hand = robot.forward_kinematics_numpy(start_q)[robot.link_names.index("panda_hand")]
lowered = T_world_hand - [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0]  # 10 cm straight down
result = planner.track_numpy(start_q, lowered)
# docs: hide
assert result.success[0] and result.q_traj.shape[1] == planner.config.num_timesteps + 1
# docs: endhide
```

### Speed and Control Rate

Plans whose config sets `retime` are retimed to the fastest motion within the robot's velocity limits and the
planner's `acceleration_limit` and `jerk_limit`. `RetimeConfig.speed_scale` runs slower: `0.5`
takes twice as long. `result.interpolate(dt, speed_scale)` samples the plan every `dt` seconds and
keeps each waypoint as a sample. Its `speed_scale` slows the plan further without replanning.
[`11_interpolated_speed.py`](../../src/robokit/examples/optimization/motion_plan/11_interpolated_speed.py) sets
both with Viser sliders.

## Batch Planning

Batch planning solves several start-goal pairs in one call. Starts and goals get a leading batch
dimension. `scene_indices[i]` picks the collision scene for query `i`; queries and scenes need not
match in number.

Here four queries use two scenes:

```text
query:          0  1  2  3
scene_indices:  0  0  1  1
```

The call is the same:

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
from robokit.assets.robots.arms import franka_panda

robot = Robot.load(
    franka_panda.URDF_PATH, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH
)
start_q = robot.spec.midrange_q.astype(np.float32)
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.utils.warp_utils import wp_vec7

# A box away from the arm's starting configuration.
T_world_box = np.eye(4, dtype=np.float32)[None]
T_world_box[:, :3, 3] = [2, 0, 0]
scene = WarpScene(1, device).add("box", [[0.1, 0.1, 0.1]], poses=wp.array(T_world_box, dtype=wp.mat44, device=device))
start_q_batch = np.tile(start_q, (4, 1))
T_world_target_batch = np.tile([0.60, 0.0, 0.40, 0, 1, 0, 0], (4, 1)).astype(np.float32)
scene = WarpScene(2, device).add(
    "box",
    np.full((2, 3), 0.1, dtype=np.float32),
    np.array([0, 1, 2], dtype=np.int32),
    poses=wp.array(np.repeat(T_world_box, 2, axis=0), dtype=wp.mat44, device=device),
)
# docs: endhide
# start_q_batch: shape (4, dofs)
# T_world_target_batch: shape (4, 7)
scene_indices = np.array([0, 0, 1, 1], dtype=np.int32)

# Here scene is a WarpScene containing scene 0 and scene 1.
planner = SegmentMotionPlanner(presets.pose_lm, robot, "panda_hand", scene=scene, device=device)
result = planner.solve_numpy(start_q_batch, T_world_target=T_world_target_batch, scene_indices=scene_indices)

q_traj_batch = result.q_traj
# docs: hide
assert q_traj_batch.shape[0] == 4
assert np.isfinite(q_traj_batch).all()
# docs: endhide
```

For a shared scene, use a one-scene `WarpScene` and fill `scene_indices` with zeros. A scene can
mix boxes, meshes, and other geometry.

## Replanning

A control loop calls the same `solve` each step, from the current state, and moves the robot to the
next trajectory frame. Goals and obstacle poses may change before any solve. Use a fast preset and
pass a `PlanState`: each solve updates it, and the next starts from it.

- MPPI keeps its sampling distribution there.
- Gradient stages keep the executed history there, which smooths the new plan into the motion, and the last goal IK,
  which the next goal IK starts at.
- A fast preset's `lock_goal=False` only pulls the short horizon towards a joint goal it may not reach.

With MPPI, solve goal IK when the pose target changes and pass the result as `target_q`.

```python
# docs: hide
# xdoctest: +SKIP
import numpy as np
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from robokit.robo import Robot

device = "cuda:0" if wp.is_cuda_available() else "cpu"
from robokit.assets.robots.arms import franka_panda

robot = Robot.load(
    franka_panda.URDF_PATH, load_collision_spheres=True, collision_spheres_path=franka_panda.COLLISION_SPHERE_PATH
)
start_q = robot.spec.midrange_q.astype(np.float32)
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import PlanState, SegmentMotionPlanner, presets
from robokit.utils.warp_utils import wp_vec7

# A box away from the arm's starting configuration.
T_world_box = np.eye(4, dtype=np.float32)[None]
T_world_box[:, :3, 3] = [2, 0, 0]
scene = WarpScene(1, device).add("box", [[0.1, 0.1, 0.1]], poses=wp.array(T_world_box, dtype=wp.mat44, device=device))
# docs: endhide
planner = SegmentMotionPlanner(presets.pose_mppi, robot, "panda_hand", scene=scene, device=device)

current = robot.state(q=wp.array(start_q[None], dtype=wp.float32, device=device))
T_world_target_wp = wp.array(
    [[0.60, 0.0, 0.40, 0.0, 1.0, 0.0, 0.0]],
    dtype=wp_vec7,
    device=device,
)
target_q_wp = wp.clone(
    planner.ik.solve(T_world_target_wp.reshape((1, 1)), init_state=current, rest_state=current).q[:1]
)

state = PlanState()
for _ in range(20):
    result = planner.solve(current.q, T_world_target=T_world_target_wp, target_q=target_q_wp, state=state)
    wp.copy(current.q, result.q_traj[:, 1])
    current.invalidate()
# docs: hide
assert np.isfinite(current.q.numpy()).all()
# docs: endhide
```

For L-BFGS, use `presets.pose_lbfgs_fast`. It solves pose IK itself, so `target_q` is optional.
A new task, such as a new map or a reset robot, starts with a new `PlanState`.

To move obstacles, call `scene.update(i, ...)` before the next solve. In tight loops, allocate input
Warp arrays once, outside the loop.

## Customization

### Objectives

Each optimizer stage holds a list of terms with their weights, margins and limits. Edit a copy of
a preset:

```python
from copy import deepcopy
from robokit.helpers.motion_plan import presets

stage = deepcopy(presets.pose_lm.stages[0])
stage.term("collision").weight = 1000.0
stage.term("collision").margin = 0.03
stage.term("position_limit").dense_term.weight = 200.0
```

For a new objective, list only the terms you want. Arguments set to a `MotionPlanContext` member,
such as `ctx.TARGET` or `ctx.START_Q`, are filled in for each query:

```python
from robokit.helpers.motion_plan import GradientTrajectoryOptimizerConfig, MotionPlanContext as ctx
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost

target = FrameCost(
    frame_index=ctx.TARGET_LINKS, T_world_target=ctx.TARGET, position_weight=400.0, orientation_weight=200.0
)
stage = GradientTrajectoryOptimizerConfig(
    terms=[
        TrajectoryCost(target, frame_indices=[-1], name="target"),
        TrajectorySmoothnessCost(weight=5.0),
    ]
)
```

Goal IK has its own term list, `config.goal_ik.terms`.

### Point clouds and depth

`SdfVolume.from_mesh`, `from_points`, and `from_depth` build collision grids. Points mark occupied
cells. Depth also marks free space, given the camera `intrinsics` and `T_world_camera` (OpenCV axes:
right, down, forward), so later depth can clear old points. Unknown space is free; pass
`unknown_is_occupied=True` to block it.

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
import numpy as np
import warp as wp
from robokit.geom import SdfVolume, WarpScene

wp.init()
points = wp.array([[0.0, 0.0, 0.6]], dtype=wp.vec3, device="cuda:0")
depth = wp.full((48, 64), 0.6, dtype=wp.float32, device="cuda:0")
intrinsics = wp.mat33(100, 0, 32, 0, 100, 24, 0, 0, 1)
T_world_camera = wp.mat44(np.eye(4))
# docs: endhide
workspace_min = np.array([-0.2, -0.2, 0.2])
workspace_max = np.array([0.2, 0.2, 1.0])
volume = SdfVolume.from_points(points, workspace_min, workspace_max)
scene = WarpScene(1, "cuda:0").add("volume", [volume])
volume.update(depth=depth, intrinsics=intrinsics, T_world_camera=T_world_camera)
```

Pass `scene` to the planner and call `volume.update` as observations arrive; `reset=True` forgets old
ones. Bounds, device and resolution are fixed; to change them, create a new volume and call
`scene.update(i, [volume])`. Bounds crop observations; they are not walls. Pass device Warp arrays to avoid
uploads. Points alone cannot mark free space, so add calibrated depth when you can.

### Humanoids

`presets.humanoid_lbfgs`, `humanoid_lbfgs_fast` and `humanoid_mppi` plan both
hands of a floating-base humanoid with its feet planted. Their `feet_position`, `feet_rotation`,
`balance` and `posture` terms are stubs. `presets.stand(config, robot, feet, q, T_world_base)` fills them
in from the standing pose, as examples 08 and 09 do.
Floating-base results also include `T_world_base_traj`. So does a fixed-base plan given a mount: pass
`start_T_world_base` and the arm plans, and is scored, standing on it.
