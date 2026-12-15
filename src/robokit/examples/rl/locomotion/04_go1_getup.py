# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Go1 getup: a Unitree Go1 dropped in a random pose learns to stand up with PPO on 4096 MuJoCo Warp worlds.

Usage:
    uv run src/robokit/examples/rl/locomotion/04_go1_getup.py --minutes 5
"""

from dataclasses import dataclass, replace

import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.locomotion.go1_getup import GO1_GETUP


@dataclass
class Args:
    minutes: float = 5.0
    """Wall time to train, compilation included."""
    num_envs: int = 4096
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    """MuJoCo Warp worlds."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    env = Env(replace(GO1_GETUP, num_envs=args.num_envs, physics=args.physics))
    policy = ppo.PPO(env, presets.go1_getup).train(env, args.minutes)
    episode = GO1_GETUP.terminations["timeout"].params["steps"]
    # the return per episode at each step's reward; `standing` (a zero-weight reward) is among the rewards
    print(ppo.evaluate(env, policy, {"episode_reward": lambda: env.reward * episode}, steps=3 * episode))
