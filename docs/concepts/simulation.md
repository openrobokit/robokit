# Simulation

## Core Idea

A simulation steps many copies of one scene, its worlds, on the GPU. Three layers keep the code that uses it
independent of the physics backend:

- **Scene**: one description of the robots, objects and sensors: an MJCF (`mjcf_scene.build_scene_spec`) or a USD
  stage (`usd_scene.load`), whichever the task's assets come in.
- **Simulation**: `Sim`, the scene's worlds, stepped by the backend `build_sim` picks (`"mjwarp"`, `"physx"`, ...).
- **Entities**: a robot's or object's state, as tasks read it: `sim.build_entity("robot/")`'s `data.joint_pos`, ...

```mermaid
flowchart LR
    SCENE["<b>Scene</b><br/><small>MJCF or USD</small>"]
    SIM["<b>Simulation</b><br/><small>Sim on mjwarp, mujoco, newton, physx or neural</small>"]
    ENT["<b>Entities</b><br/><small>robot/, cube/: joint_pos, body_link_pos_w</small>"]
    TASK["<b>Env tasks</b>"]

    SCENE -->|"build"| SIM
    SIM --> ENT
    ENT --> TASK
```

## Backends

| `physics=` | Settings | Solver | Runs on | From MJCF | From USD |
| --- | --- | --- | --- | --- | --- |
| `"mjwarp"` (default) | `MjWarpConfig` | MuJoCo | GPU | native | `usd_scene.load` |
| `"mujoco"` | `MujocoConfig` | MuJoCo | CPU | native | `usd_scene.load` |
| `"newton"` | `NewtonConfig` | Newton (MuJoCo Warp or Featherstone) | GPU | native | `usd_scene.load` |
| `"physx"` | `PhysXConfig` | PhysX TGS | GPU | `to_usd` | `usd_scene.load`, then `to_usd` |
| `"neural"` | `NeuralConfig` | learned (`NeuralDynamics`) | GPU | native | `usd_scene.load` |

A USD scene enters through Newton's importer (`usd_scene.load`) as a MuJoCo model. PhysX and ovrtx get USD back
(`mjcf_scene.to_usd`). Engine-only settings survive conversion as that engine's attributes (`mjc:*` in USD).

Deformables depend on the engine:

- MuJoCo flexes (cloth, cables, soft solids: `tasks.soft.panda_flex_lift`): `"mjwarp"`, `"mujoco"` and `"neural"`.
  Both renderers draw them.
- Particles or rods coupled to the rigid bodies (`build_sim(..., deformable=...)`: `tasks.soft.panda_shoelace`):
  `"newton"` only.

Every backend is a `robokit.sim.Sim`. The base holds the worlds' MuJoCo-layout data, per-world model rows, `reset`,
scenes and `forward()`; a backend implements only `step()`. The backends (`robokit.sim.backends`) are private: outside
`robokit.sim`, code builds one with `build_sim` and names only `robokit.sim.__all__`.

Another engine steps that data and reads the model's per-world rows (masses, friction, gains) at each reset. A
`NeuralDynamics` sees them only as its context (`NeuralConfig.context`).

## Switching

`EnvConfig.physics` names a backend or holds its settings, and `Env` simulates the task's same `Scene` on it:

```python
# docs: hide
# xdoctest: +SKIP
from dataclasses import replace

from robokit.env import Env

# docs: endhide
from robokit.sim import NeuralConfig, NewtonConfig
from robokit.tasks.classic_control.cartpole_swingup import SWINGUP

env = Env(replace(SWINGUP, physics="newton"))  # Newton's defaults, with the task's tuning
env = Env(replace(SWINGUP, physics=NewtonConfig(solver="featherstone")))  # settings of your own
env = Env(replace(SWINGUP, physics=NeuralConfig("cartpole.pt")))  # a trained NeuralDynamics in place of physics
```

The RL examples take the same choice as `--physics newton`.
[`basic/sim/01_backends.py`](../../src/robokit/examples/basic/sim/01_backends.py) runs tasks (a cartpole, a
Franka Panda by a cube) on each backend and draws them with each renderer, a video tile per run.
[`basic/sim/02_libero.py`](../../src/robokit/examples/basic/sim/02_libero.py) downloads a LIBERO task and steps it on
one CPU world, as LIBERO does, then on 2048 MuJoCo Warp worlds.

## Rendering

| `renderer=` | Engine | Look | From MJCF | From USD |
| --- | --- | --- | --- | --- |
| `"mujoco"` (default) | MuJoCo Warp's batched GPU renderer | fast, plain | native | `usd_scene.load` |
| `"ovrtx"` | RTX path tracing | photoreal, slower | `to_usd` | native (`usd=`) |
| `"gl"` | MuJoCo's OpenGL renderer, a world at a time | MuJoCo's viewer | native | |

`EnvConfig.renderer` picks one, as `physics` picks the backend: `replace(TASK, renderer="ovrtx")`. `"gl"` draws each
world's own MuJoCo data, so a CPU world's pictures are those its benchmark's renderer draws (LIBERO's). A task names its
cameras in `EnvConfig.cameras`, each a `RenderConfig` (an MJCF camera or a pose, its size, depth, segmentation); `Env`
builds them as `env.cameras`, whose observations read their pictures. `env.render()` draws `EnvConfig.render`, or
without one an overview of the robot (`overview`). Every picture is of the state as it is now, whatever the step left:

```python
# docs: hide
# xdoctest: +SKIP
from dataclasses import replace

from robokit import mdp
from robokit.env import Observation
from robokit.sim import RenderConfig


# docs: endhide
TASK_RGB = replace(
    TASK,
    cameras={"camera": RenderConfig("wrist", (128, 128))},  # an MJCF camera, or `T_world_cam` and `fovy`
    render=RenderConfig((1.0, -1.0, 0.8, 0.82, 0.42, 0.18, 0.34), (320, 240), fovy=60),  # `env.render()`'s
    observations={"pixels": [Observation(mdp.rgb)]},  # `env.cameras["camera"].render()`: (num_envs, 128, 128, 3)
)
```

Both read only the worlds' MuJoCo-layout data, so they draw any backend. `"ovrtx"` (the `ovrtx` extra, Python
3.10-3.12) draws `mjcf_scene.to_usd(sim.mjm)`, cloned once per world. Each body sits at its pose in `sim.data`, and each
primitive at its world's size. As in MuJoCo, a plane shows only from its front. It draws no MuJoCo textures.

## A Backend-Independent Task

A task touches the simulation only through its scene, `build_sim`, entities and the model's per-world fields:

```python
# docs: hide
# xdoctest: +SKIP
import torch

from robokit.env import Env, Scene
from robokit.sim import mjcf_scene


# docs: endhide
def build_scene() -> Scene:
    spec = mjcf_scene.build_scene_spec([(robot_spec, pose)])  # one scene: an MJCF, or usd_scene.load(path)
    return Scene(spec)  # a description: `Env` simulates it on `EnvConfig.physics`, in `num_envs` worlds


def height(env: Env) -> torch.Tensor:
    return env.sim.entity("robot").data.body_link_pos_w[:, 0, 2]  # an entity (`robot/*`), not sim.data.xpos


def randomize(env: Env, mask: torch.Tensor):
    env.sim.set_random("body_mass", (body,), 0.9, 1.1)  # a model field: every engine reads it at reset
```
