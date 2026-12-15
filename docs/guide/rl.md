# RL

| ![A G1 tracking a LAFAN1 dance](https://openrobokit.com/assets/docs/robokit/assets/rl/g1-tracking.webp) | ![A Go1 following joystick commands](https://openrobokit.com/assets/docs/robokit/assets/rl/go1-joystick.webp) |
| --- | --- |
| A G1 tracks a LAFAN1 dance. | A Go1 follows joystick commands. |

`robokit.helpers.rl` trains policies on batched GPU simulations, with features including PPO and CUDA-graphed
updates.

This tutorial covers the main RL workflows. The examples' envs run on
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (`physics="mjwarp"`); install it with the `mj` and `mjwarp`
[extras](installation.md#extras), and PyTorch with a `pt-*` extra. Complete runnable examples are in
[`src/robokit/examples/rl`](../../src/robokit/examples/rl/).

## How RL Works

Each PPO update follows three steps:

1. Roll the actor out for `horizon` steps in every world of the env.
2. Update the actor and the critic on that rollout over several epochs.
3. Adapt the learning rate to the policy's KL divergence.

```mermaid
flowchart TD
    INPUT[Input<br/><br/>Env of batched GPU worlds]

    subgraph TRAINING[Training]
        direction TB
        ROLL[1. Roll out the actor]
        UPDATE[2. Update actor and critic]
        ADAPT[3. Adapt the learning rate]
        ROLL --> UPDATE --> ADAPT
        ADAPT -->|repeat| ROLL
    end

    ACTOR[Return the actor]

    INPUT --> ROLL
    ADAPT --> ACTOR
```

The env's tensors stay on the GPU, so no step waits for the host. After a few warm-up updates, each
update replays as one CUDA graph. Each env step replays as CUDA graphs around the physics (`Env.rollout_graph`) when
the task's parts keep their state in place; otherwise it stays eager, and the log says why.

## Environments

An env is a `robokit.env.Env` (see [Env](../concepts/env.md)), in sim and on real robots alike: a gymnasium
`VectorEnv` of `num_envs` worlds on `device`, with the control step `dt` and the `action_names`. Its tensors stay on
the GPU, each with a leading world axis. The learners call gymnasium's two methods:

| Method | What it does |
| --- | --- |
| `step(action)` | Acts; returns `(obs, reward, terminated, truncated, info)`, `info["rewards"]` each reward's mean by name. |
| `reset(seed=None, options=None)` | Resets the worlds `options["reset_mask"]` marks (every world without it); returns `(obs, info)`. |

Worlds never reset on their own (gymnasium's `AutoresetMode.DISABLED`): after each step the learners reset the ended
ones with `env.reset(options={"reset_mask": terminated | truncated})`. The observation is `{"policy": ..., "critic":
...}`, the policy's and the critic's. A task is an `EnvConfig` that `Env(config)` runs; a hand-written env, such as the
toy below, subclasses `Env` and writes three methods instead, which `step` and `reset` run:

| Method | What it does |
| --- | --- |
| `get_observation()` | Returns the observation; an entry `t/<name>`, if there, is when `<name>` was read (s). |
| `send_action(action)` | Acts; returns `reward`, `terminated` and `truncated` per world, the rest becoming `step`'s `info`, such as `success`, whether each world's task holds now. |
| `reset_worlds(mask)` | Starts new episodes in the worlds `mask` marks. |

PPO and FastSAC size their networks from `single_observation_space` and `single_action_space`. An env may also define
`curriculum(step)`, which the learners call with the env steps so far, and `action_bound`, the bound of
`single_action_space`, which FastSAC's actions span (1 without a bound). Its `robot_path` may name its robot's URDF or
MJCF, whose joints the `action_names` name, for `robo.Robot.load` to plan with.

The `robokit.tasks` and `examples/rl` trees share the categories `classic_control`, `locomotion`, `gripper`, `dex`, and `soft`.

## Other benchmarks' tasks

`robokit.tasks.benchmarks` holds other benchmarks' tasks, such as LIBERO's (`benchmarks/libero.py`), run from their
native exports as their own simulators run them. `robokit.assets.libero.fetch("libero_goal-0")` downloads a LIBERO or
LIBERO-Pro task once (`examples/basic/sim/02_libero.py`). One CPU world (`MujocoConfig()`, the default) steps and draws as
the benchmark does, bit for bit on the MuJoCo its export records. `MjWarpConfig(legacy_boxes=True)` collides box pairs as
MuJoCo 3.3 to 3.11 did. It trades exactness for close verdicts: 99.3% of 1,337 LIBERO solution replays agree, and C
MuJoCo 3.17 alone 98.1%. It pays off only at large batches: 84x one CPU world at 2048 worlds, slower at 1.

## Basic PPO

A `PPO` holds an actor and a critic. Each `update(env)` rolls out once and updates once; the caller owns
the loop. This trains on a toy env where actions near zero pay:

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS==1,module:torch)
import torch

from robokit.env import Env

obs, done = torch.zeros(64, 3, device="cuda"), torch.zeros(64, dtype=torch.bool, device="cuda")


class Bandit(Env):
    num_envs, device, dt, action_names = 64, "cuda", 0.02, ("x", "y")

    def reset_worlds(self, mask):
        pass

    def get_observation(self):
        return dict(policy=obs, critic=obs)

    def send_action(self, a):
        return dict(reward=-(a**2).sum(1), terminated=done, truncated=done, rewards=dict(effort=(a**2).mean()))


env = Bandit()
# docs: endhide
from robokit.helpers.rl import ppo

learner = ppo.PPO(env, ppo.PPOConfig())
for _ in range(10):
    learner.update(env)

score = ppo.evaluate(env, ppo.ActorPolicy(learner.actor), steps=100)  # each reward's mean per step, and terminations
# docs: hide
assert set(score) == {"effort", "terminations"}
# docs: endhide
```

`learner.actor(obs)` returns the mean action; `learner.train` returns the actor as a `Policy` (`ppo.ActorPolicy`). `PPOConfig` holds the PPO settings, such as `horizon`, `epochs`, `lr`, `kl`, `entropy` and `hidden`; `robokit.helpers.rl.presets` has each task's (`presets.lift`).

`PPO(env, config, actor=..., critic=...)` swaps in your own networks, as `gripper/06_nist_assembly.py` and
`dex/01_rotate.py` do. `extra_loss(mean, minibatch)` adds to the actor's loss, and an observation's
`"label"` joins the minibatch for it, such as a planner's actions to pull the policy toward.
`normalize_rollout` updates the actor's normalizer at each rollout step and the critic's before the epochs, not both
after the update; examples 15, 17 and 18 were tuned with that timing.

## Examples

| Example | Task |
| --- | --- |
| [`classic_control/01_cartpole.py`](../../src/robokit/examples/rl/classic_control/01_cartpole.py) | A cart swings up and balances a pole. |
| [`dex/01_rotate.py`](../../src/robokit/examples/rl/dex/01_rotate.py) | A hand (`--hand`, Sharpa's by default) spins a cylinder from joint angles and fingertip forces alone, trained by PPO in 10 min; `deploy` runs it on the real Sharpa hand. |
| [`dex/02_reorient.py`](../../src/robokit/examples/rl/dex/02_reorient.py) | A hand (LEAP by default, `--hand`) turns a cube to goal after goal. |
| [`dex/03_supermimic_reorient.py`](../../src/robokit/examples/rl/dex/03_supermimic_reorient.py) | A hand (Wuji Hand 1 by default, `--hand`) turns a cube to goal after goal, trained through a learned world model. |
| [`dex/04_pen_spin.py`](../../src/robokit/examples/rl/dex/04_pen_spin.py) | A hand (`--hand`, Sharpa's by default) twirls a pen on any physics backend (`--physics`). Train PPO, or distill an RGB student of Sharpa's with ovrtx. |
| [`gripper/01_lift.py`](../../src/robokit/examples/rl/gripper/01_lift.py) | A Yam arm carries a cube to random targets. |
| [`gripper/02_panda_pick.py`](../../src/robokit/examples/rl/gripper/02_panda_pick.py) | A Panda picks up a cube and brings it to a target. |
| [`gripper/03_panda_cabinet.py`](../../src/robokit/examples/rl/gripper/03_panda_cabinet.py) | A Panda pulls a drawer open. |
| [`gripper/04_aloha_handover.py`](../../src/robokit/examples/rl/gripper/04_aloha_handover.py) | Two ALOHA arms pass a box between grippers. |
| [`gripper/05_aloha_peg.py`](../../src/robokit/examples/rl/gripper/05_aloha_peg.py) | Two ALOHA arms push a peg into a socket. |
| [`gripper/06_nist_assembly.py`](../../src/robokit/examples/rl/gripper/06_nist_assembly.py) | A Panda inserts pegs and meshes gears on the NIST assembly board. |
| [`locomotion/01_joystick.py`](../../src/robokit/examples/rl/locomotion/01_joystick.py) | A Go1 or G1 tracks twist commands. |
| [`locomotion/02_rough_joystick.py`](../../src/robokit/examples/rl/locomotion/02_rough_joystick.py) | A Go1 or G1 tracks twist commands on rough terrain. |
| [`locomotion/03_h1_gait.py`](../../src/robokit/examples/rl/locomotion/03_h1_gait.py) | An H1 walks at a commanded step rate and swing height. |
| [`locomotion/04_go1_getup.py`](../../src/robokit/examples/rl/locomotion/04_go1_getup.py) | A Go1 stands up from a random pose. |
| [`locomotion/05_go1_handstand.py`](../../src/robokit/examples/rl/locomotion/05_go1_handstand.py) | A Go1 balances on its front feet. |
| [`locomotion/06_g1_tracking.py`](../../src/robokit/examples/rl/locomotion/06_g1_tracking.py) | A G1 tracks a LAFAN1 dance. |
| [`locomotion/07_supermimic.py`](../../src/robokit/examples/rl/locomotion/07_supermimic.py) | A G1 learns all 40 LAFAN1 clips through a learned world model (SuperMimic), on 1 to 4 GPUs; its task, `G1_LAFAN1`, is an `EnvConfig` PPO trains too. |

### Classical control

Each domain defines its scene in Python and exposes named `EnvConfig` presets. The training example runs all 31
registered variants across 13 domains, including on CPU MuJoCo and CUDA MuJoCo Warp. The parity tests use
DeepMind Control Suite as the reference. [Upstream sources](../../src/robokit/tasks/classic_control/UPSTREAM.md)

```sh
uv run src/robokit/examples/rl/classic_control/02_train.py --list-tasks
uv run src/robokit/examples/rl/classic_control/02_train.py --physics mujoco --domain cartpole --task swingup
uv run src/robokit/examples/rl/classic_control/02_train.py --physics mjwarp --domain cartpole --task swingup
```

The original RoboKit CartPole example uses `--task swingup` or `--task balance`.
