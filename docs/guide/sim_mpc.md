# Sim MPC

| ![A G1 lifting and carrying a box](https://openrobokit.com/assets/docs/robokit/assets/simulation/g1-box.webp) | ![A Sharpa hand spinning a pen](https://openrobokit.com/assets/docs/robokit/assets/simulation/pen.webp) |
| --- | --- |
| A G1 lifts and carries a box. | A Sharpa hand spins a pen in its fingers. |

`robokit.helpers.sim_mpc` is sampling MPC in simulation, with features including motion-capture
tracking, legged gaits, hand-object manipulation, pushing, and batched scenes.

This tutorial covers the main SimMPC workflows. Rollouts run in
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (`build_sim(..., "mjwarp")`) or
[Newton](https://github.com/newton-physics/newton) (`"newton"`, its settings `NewtonConfig(...)`);
install MuJoCo Warp with the `mj` and `mjwarp` [extras](installation.md#extras), Newton with `newton`. Complete runnable examples are in [`src/robokit/examples/optimization/sim_mpc`](../../src/robokit/examples/optimization/sim_mpc/).

## How SimMPC Works

`SimMPC(config, env)` plans for every world of an `Env` (see [Env](../concepts/env.md)). It rolls its task out in
`num_samples` copies of each world, and each `get_action(obs)` starts them from `env.get_state()`, then follows four
steps:

1. Sample action offsets around the current plan; draw zero is the plan itself, and the first iteration's last
   `wide_ratio` share is drawn `wide_scale` times wider.
2. Roll every draw out for `horizon_steps` env steps and sum its cost, -weight x value of each reward.
3. Move the plan to the draws' softmax-weighted mean (MPPI), or the cheapest `elite_ratio` share's; repeat
   `max_iterations` times, the noise scaled by `noise_decay` each time. `std_gamma` refits the noise toward the draws'
   weighted spread, and `std_range` carries it into the next plan (CEM), on the GPU.
4. Return the first `ctrl_steps` actions and shift the plan forward.

```mermaid
flowchart TD
    INPUT[Input<br/><br/>The env's state]

    subgraph PLANNING[Planning]
        direction TB
        SAMPLE[1. Sample action offsets]
        ROLL[2. Roll out and score]
        MOVE[3. Move the plan]
        SAMPLE --> ROLL --> MOVE
        MOVE -->|repeat| SAMPLE
    end

    OUTPUT[Return the next actions]

    INPUT --> SAMPLE
    MOVE --> OUTPUT
```

Actions are offsets interpolated between nodes every `node_steps` steps; `mdp.ReferenceTarget` adds them to a
reference command. The softmax `temperature` is in units of the draws' cost spread, as in DIAL-MPC. Everything runs
on the current device with no read back; on a CUDA GPU each rollout step replays captured CUDA graphs, and the CPU is
much slower.

## Basic SimMPC

A task is an `EnvConfig` whose scene describes the model, whose components hold the reference commands and the cost
terms, and whose rewards wrap those terms. This drives a cart on a slide joint from `x = 0` to `x = 0.3`:

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:mujoco_warp,module:torch)
# docs: endhide
import mujoco
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.helpers.sim_mpc import SimMPC, SimMPCConfig
from robokit.sim import SimDriver
from robokit.costs import SensorCost

XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="cart">
      <joint name="x" type="slide" axis="1 0 0" damping="5"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><position joint="x" kp="50"/></actuator>
  <sensor><jointpos name="x" joint="x"/></sensor>
</mujoco>
"""


def build_scene() -> Scene:
    return Scene(mujoco.MjModel.from_xml_string(XML))


X = SensorCost(np.full((1, 1), 0.3), weight={"x": 100.0})  # a cost: x to 0.3
CART = EnvConfig(
    num_envs=1,  # one instance; the rollouts run num_samples copies of it
    dt=0.01,
    scene=build_scene,
    devices={"cart": SimDriver},
    components={"action": mdp.ReferenceTarget, "x": Use(mdp.CostReward, term=X)},  # the reference: zeros
    actions=Action(mdp.ReferenceTarget.targets, device="cart"),  # the reference + the action
    observations={"policy": [Observation(mdp.measurement, device="cart")]},
    rewards={"x": Reward(mdp.CostReward.cost, weight=-1.0)},
)
env = Env(CART)
config = SimMPCConfig(num_samples=64, horizon_steps=30, node_steps=10, ctrl_steps=10, max_iterations=4, ctrl_std=0.1)
mpc = SimMPC(config, env)
obs, info = env.reset()
qpos = []
for _ in range(10):
    for action in mpc.get_action(obs):  # (ctrl_steps, num_envs, actions); the plan then shifts by ctrl_steps
        qpos.append(env.sim.data.torch.qpos[0].clone())
        obs, reward, terminated, truncated, info = env.step(action)
qpos = torch.stack(qpos).cpu().numpy()  # (steps, nq), row k is the state at step k
# docs: hide
assert abs(qpos[-1, 0] - 0.3) < 0.05, qpos[-1, 0]
# docs: endhide
```

`mpc.costs` then holds each iteration's plan and cheapest-draw cost per world, on the device.

- Rollouts whose rewards are all `mdp.CostReward`s, and whose action is a `ReferenceTarget` on every actuator, step as
  one Warp graph each.
- The env that executes needs no rewards: `SimMPC(config, Env(replace(TASK, rewards={})), TASK)` skips scoring its
  steps.
- `SimMPCConfig.preset(family, **overrides)` starts from a task family's settings, in env steps. The families:
  `"tracking"` (a reference motion at 100 Hz, as SPIDER), `"locomotion"` (whole body at 50 Hz) and `"in_hand"`
  (dexterous manipulation at 200 Hz). `robokit.helpers.sim_mpc.presets` has each example task's settings
  (`presets.fr3_push`); a script sets only `ctrl_std`, its robot's noise per action.
- `ctrl_std` sets each action's sampling noise. `Use(mdp.ReferenceTarget, bounds=...)` bounds the commands (default: the
  actuator ranges). `clamp_draws` bounds the draws too, so plans move to the mean of the commands their draws ran.
- SimMPC simulates the task's scene again for its rollouts, so size its contact buffers per world:
  `Scene(model, data=data, nconmax=..., njmax=...)`.
- Data the rollouts must see as it changes, such as a goal, is a Warp reference they share with the env, written in
  place. A component's per-world array also reaches them: `Env.get_state` copies it.

## Costs

A cost is a `robokit.costs` term that reads the simulator's arrays after each step. The task lists it as
`Use(mdp.CostReward, term=TERM)` (the term, or `"<component>.<attribute>"`) in `components`, and as `Reward(mdp.CostReward.cost, weight=-1.0)`. Row `k` of a reference array describes env step `k`.

| Cost | Per step |
| --- | --- |
| `StateCost(qpos_ref, qvel_ref, dof_weight)` | Weighted `qpos` and `qvel` error to the reference. |
| `SensorCost(sensor_ref, weight)` | Weighted error of the named sensors to the reference. |
| `ControlCost(weight, ctrl_ref)` | Weighted squared deviation of the controls from `ctrl_ref`. |
| `AlignCost(origin, sensor, target_ref, weight)` | Pushes an object toward a goal. |
| `ContactCost(geoms, target, radius, allowed, weight, penalty, margin)` | Rewards contacts in target discs (or a `box` around each target, at a `height`); penalizes touches outside allowed ones. |
| `GraspCost(gripper, obj, offset, weight)` | Distance from a gripper body to an object body. |

The reward's `-weight` scales its cost at every step, and its `terminal` (default: `terminal_scale` x the running
scale) at the horizon's last step; `weight=0.0` with a `terminal` makes it terminal-only. Any other reward of the task
is a cost too, so SimMPC plans for RL tasks as they are.

### Custom Costs

A new cost subclasses `Cost`: its constructor stores `SimContext` placeholders, `resolve` swaps them
for the simulator's arrays, and `compute_weighted_cost` launches Warp kernels. Costs read only
`SimContext` values, so one can be checked without a simulator:

```python
import numpy as np
import warp as wp
from robokit.costs import ControlCost, SimContext

context = {
    SimContext.CTRL: wp.array([[1.0, 2.0], [0.0, 1.0]], dtype=float, device="cpu"),
    SimContext.CLOCK: wp.array([0, 0, 1], dtype=int, device="cpu"),
    SimContext.NUM_INSTANCES: 1,
    SimContext.WORLDS_PER_INSTANCE: 2,
}
term, out = ControlCost(weight=[0.5, 1.0]), wp.zeros(2, dtype=float, device="cpu")
term.resolve(None, context)
term.compute_weighted_cost(None, out_cost=out)  # each world's 0.5 * u0**2 + 1.0 * u1**2
# docs: hide
assert np.allclose(out.numpy(), [4.5, 1.0])
# docs: endhide
```

## Faster Planning

`SimMPC(config, env, task=...)` rolls out another task instead of the env's, such as one with a cheaper model, if its
state (`nq`, `nv`, `nu`, `nsensordata`) and actions match:

- `SceneConfig(max_hull_vertices, qpos_ref).apply(spec)` caps each mesh's convex hull and keeps
  only the contact pairs that come near along the motion, for a cheaper planning model.

Contacts exist only near a geom. To reward a foot before it lands, give the planning model geoms that
detect far but push at the usual distance: `margin="1" gap="0.999"` before MuJoCo 3.10, and
`margin="0.001" gap="0.999"` from 3.10.

## Batch Planning

Each world of the env is an instance: an env of `num_envs` worlds plans them all at once, such as several clips of
one scene. Per-instance data, such as `ctrl_ref` and reference arrays, takes a leading instance axis or is shared
without one. Rollout worlds are instance-major.

Instances whose scenes differ, such as one hand with a different object each, build
`build_sim(specs, "mjwarp", [config.num_envs // len(specs)] * len(specs))`, so the env and the rollouts split their worlds
over the scenes the same way. The scenes must share bodies, joints, actuators and sensors.

[`15_batch.py`](../../src/robokit/examples/optimization/sim_mpc/15_batch.py) tracks SPIDER's 200 clips this way, 50 an env (`--fast`, `presets.hand_retargeting_fast`: all 200).

## Control Maps

`mdp.ReferenceTarget(control=...)` turns the commands into actuator controls before every step.
`CartesianControl(model, body, ...)` reads the first six commands as a world-frame twist of `body` and
solves damped least squares for joint velocities; the scene needs velocity actuators on scalar joints.
