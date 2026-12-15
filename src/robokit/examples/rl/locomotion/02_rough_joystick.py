# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Rough joystick: a Unitree Go1 or G1 learns to track twist commands over stairs, slopes and bumps with a height scan.

Usage:
    uv run src/robokit/examples/rl/locomotion/02_rough_joystick.py go1 --minutes 10            # Go1
    uv run src/robokit/examples/rl/locomotion/02_rough_joystick.py g1 --minutes 20             # G1
"""

from dataclasses import dataclass, replace
from typing import Literal

import tyro

from robokit import mdp
from robokit.env import Env, Reward
from robokit.helpers.rl import fastsac, ppo
from robokit.tasks.locomotion.rough_joystick import G1, GO1


@dataclass
class Args:
    robot: tyro.conf.Positional[Literal["go1", "g1"]] = "go1"
    minutes: float = 1.0
    """Wall time to train, compilation included."""
    energy: float = 0.0
    """The weight of the mechanical power penalty."""
    algo: Literal["ppo", "fastsac"] = "ppo"
    num_envs: int = 4096
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""


if __name__ == "__main__":
    args = tyro.cli(Args)
    config = replace({"go1": GO1, "g1": G1}[args.robot], num_envs=args.num_envs, physics=args.physics)
    if args.energy:
        config = replace(config, rewards={**config.rewards, "energy": Reward(mdp.energy, weight=-args.energy)})
    env = Env(config)
    if args.algo == "fastsac":
        policy = fastsac.train(env, args.minutes)
    else:
        policy = ppo.PPO(env).train(env, args.minutes)
    print(ppo.evaluate(env, policy))
