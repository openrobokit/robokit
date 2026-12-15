# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,newton,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Cartpole: a cart learns to swing up (or balance) a pole with PPO on 4096 MuJoCo Warp worlds, then is scored.

Usage:
    uv run src/robokit/examples/rl/classic_control/01_cartpole.py --task swingup --minutes 1
    uv run src/robokit/examples/rl/classic_control/01_cartpole.py --task balance --physics newton
"""

from dataclasses import dataclass, replace
from typing import Literal

import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.classic_control.cartpole_swingup import BALANCE, SWINGUP


@dataclass
class Args:
    task: Literal["swingup", "balance"] = "swingup"
    minutes: float = 1.0
    """Wall time to train, compilation included."""
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    config = replace({"swingup": SWINGUP, "balance": BALANCE}[args.task], physics=args.physics)
    env = Env(config)
    learner = ppo.PPO(env, presets.cartpole)
    policy = learner.train(env, args.minutes)
    episode = config.terminations["timeout"].params["steps"]
    # the return per episode at each step's reward (at most 50)
    print(ppo.evaluate(env, policy, {"episode_reward": lambda: env.reward * episode}, episode))
