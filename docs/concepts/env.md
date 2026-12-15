# Env

## Core Idea

robokit splits every environment into two layers: the `Env` and its devices.

- **Env**: MDP processing of actions, observations, rewards and terminations. What the policy observes comes from
  device measurements; rewards, terminations and resets, which run only in sim, may also read the simulator.
- **Devices**: take commands and return measurements. They are a simulation (MuJoCo Warp) or hardware (a robot).

```mermaid
flowchart TB
    POLICY["<b>Policy</b><br/><small>Actor, MPC</small>"]
    ENV["<b>Env</b><br/><small>runs an EnvConfig: SWINGUP, LIFT, ROTATE</small>"]
    DEV["<b>Device</b><br/><small>sim: SimDriver<br/>real: XArmDriver, SharpaDriver, RealSenseCamera</small>"]

    POLICY -->|"step(action)"| ENV
    ENV -->|"obs, reward, terminated"| POLICY
    ENV -->|"send_command()"| DEV
    DEV -->|"get_measurement()"| ENV

    classDef env fill:#E4F2E1,stroke:#5B8F55
    classDef dev fill:#E2ECF8,stroke:#4F7BAA
    class ENV env
    class DEV dev
```

### Loop

`Env` is a gymnasium `VectorEnv` over `num_envs` worlds; sim or real, it runs the same loop:

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:torch)
from dataclasses import replace

import torch

from robokit.env import Env, Policy
from robokit.tasks.classic_control.cartpole_swingup import SWINGUP


class RandomPolicy(Policy):
    def get_action(self, obs):
        return torch.rand(env.action_space.shape, device=env.device) * 2 - 1


env, policy = Env(config=replace(SWINGUP, num_envs=4)), RandomPolicy()
# docs: endhide
obs, info = env.reset(seed=0)
for _ in range(100):
    action = policy.get_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    # Reset only the finished worlds
    obs, info = env.reset(options={"reset_mask": terminated | truncated})
# docs: hide
assert reward.shape == (4,)
# docs: endhide
```

## EnvConfig

A task is an `EnvConfig`, and `Env(config)` runs it; no task subclasses `Env`. Each entry wraps a function of the env
that returns one value per world, with its weight or flags and its keyword arguments. Shared functions live in
`robokit.mdp`, which find the scene's parts by name (`entity="robot"`, `sensor=...`); a task's own live in its module:

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:torch)
import math

# docs: endhide
from robokit import mdp
from robokit.env import Action, EnvConfig, Observation, Reset, Reward, Termination
from robokit.sim import SimDriver
from robokit.tasks.classic_control.cartpole_swingup import build_scene, smooth, state

SWINGUP = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,  # the MuJoCo scene: a cart on a slider, a pole on a hinge
    devices={"cart": SimDriver},  # the slider's motor, built from the sim
    actions=Action(mdp.raw_action, device="cart"),
    observations={"policy": [Observation(state)], "critic": [Observation(state)]},
    rewards={"smooth_reward": Reward(smooth, weight=1.0)},
    terminations={"timeout": Termination(mdp.time_out, time_out=True, steps=1000)},
    resets={"joints": Reset(mdp.reset_joints, entity="cartpole", home=(0.0, math.pi), offset=(0.0, 0.034))},
)
```

| Entry | Function | Kind |
| --- | --- | --- |
| `Action(fn, device, clip=None)` | `fn(env, action)`: the device's targets | `mdp.raw_action`, `mdp.JointTarget.targets` |
| `Observation(fn, noise=0.0)` | `fn(env)` `(num_envs, ...)`, plus U(-`noise`, `noise`) | `mdp.joint_pos`, `mdp.base_lin_vel` |
| `Reward(fn, weight)` | `fn(env)` `(num_envs,)`; the step's: the weighted sum x `dt` | `mdp.action_rate_l2`, `mdp.contact` |
| `Termination(fn, time_out=False)` | `fn(env)` `(num_envs,)`, ending episodes where nonzero | `mdp.time_out`, `mdp.tilted` |
| `Reset(fn)` | `fn(env, mask)`: new episodes in the `mask` worlds | `mdp.reset_joints`, `mdp.reset_base` |
| `Event(fn)` | `fn(env)` after each step's rewards | `mdp.Push.apply`, `mdp.FirstEpisode.record` |

State lives in `components`, each a `Component` subclass (or `Use(cls, **params)`); entries use its methods, as
`Reward(Motion.body_pos, weight=1.0)`. Its `__init__` takes the components it needs, annotated with their class.
`Env` calls each component's `reset(mask)` and `step(env)`.
Components update tensors in place (`copy_`), so learners can replay each step as CUDA graphs (`Env.rollout_graph`).
`build_scene()` returns a plain `Scene`, the task's assets; `Env` simulates it, parts by name (`env.sim.entity`).
Pyright checks each entry's parameters; `EnvConfig.check()`, which `Env` runs, rejects a class outside `components`.
A step sends the action, steps the sim, reads the devices, then scores terminations, rewards, events and
observations.

## Task modules

A variant binds its builder's keyword parameters: `scene=Build(build_scene, poles=2)`.
A task whose scene is a finished MJCF file has no builder: `scene=Scene(path)` loads it unchanged.
`test_style.py` holds every task module to one layout: one plain-scene builder and configs at module level.
It also bans lambdas, closures, private imports between tasks and names the configs never use.
Each `mdp` name serves two or more tasks.

## Solvers

Solvers call only `reset` and `step`, so any solver runs any task. Each tab solves `SWINGUP`.

=== "PPO"
```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:torch)
from robokit.env import Env
from robokit.helpers.rl import ppo
from robokit.tasks.classic_control.cartpole_swingup import SWINGUP

minutes = 0.02  # the doctest's budget; about a minute swings it up
# docs: endhide
env = Env(SWINGUP)
learner = ppo.PPO(env, ppo.PPOConfig(hidden=(64, 64), horizon=32))
policy = learner.train(env, minutes)  # a Policy: obs -> actions
```
=== "MPC"
```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:torch)
from dataclasses import replace

from robokit.env import Env
from robokit.helpers.sim_mpc import SimMPC, SimMPCConfig
from robokit.tasks.classic_control.cartpole_swingup import SWINGUP

steps = 2  # the doctest's budget; 200 swing it up
# docs: endhide
env = Env(replace(SWINGUP, num_envs=1))
mpc = SimMPC(SimMPCConfig(num_samples=256, horizon_steps=40, node_steps=4, ctrl_steps=1, ctrl_std=0.5), env)
obs, info = env.reset(seed=0)
for _ in range(steps):
    for action in mpc.get_action(obs):  # `ctrl_steps` actions per plan
        obs, reward, terminated, truncated, info = env.step(action)
```

`SimMPC(config, env)` rolls `num_samples` copies of each world of the same task out from `env.get_state()` and
scores them by the task's rewards, in steps of `env.dt`. A `robokit.costs` cost is a reward through
`mdp.CostReward`, so RL and MPC optimize one objective: `Use(mdp.CostReward, term=<the term>)` in `components`
and `Reward(mdp.CostReward.cost, weight=-1.0)`.

## Real Deployment

The same config runs on the real robot with its devices swapped and no scene. There, `Env` runs only the action and
the observations, builds only the components they use, and waits out `dt` of wall-clock time each step:

```python
# docs: hide
# xdoctest: +SKIP
from dataclasses import replace

from robokit.env import Env, Observation, Use
from robokit.real import SharpaDriver, SharpaDriverConfig
from robokit.tasks.dex.rotate import ROTATE, History

# docs: endhide
train = Env(config=replace(ROTATE, num_envs=4096))  # 4096 MuJoCo Warp worlds
deploy = Env(
    config=replace(
        ROTATE,
        num_envs=1,
        scene=None,
        devices={"hand": SharpaDriver(SharpaDriverConfig())},  # the real hand
        observations={"policy": [Observation(History.observation)]},
        components={**ROTATE.components, "policy/0": Use(History, qnoise=0.0, delay=0.0)},  # without the sim's noise
    )
)
deploy.connect()
obs, info = deploy.reset()
```
