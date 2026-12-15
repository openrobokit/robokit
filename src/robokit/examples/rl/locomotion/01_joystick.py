# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Joystick: a Unitree Go1 or G1 learns to track twist commands on flat ground, on 4096 MuJoCo Warp worlds.

Usage:
    uv run src/robokit/examples/rl/locomotion/01_joystick.py go1 --minutes 2                   # Go1
    uv run src/robokit/examples/rl/locomotion/01_joystick.py g1 --minutes 5                    # G1
    uv run src/robokit/examples/rl/locomotion/01_joystick.py g1 --minutes 5 --energy 0.001     # G1, a smoother gait
"""

from dataclasses import dataclass, replace
from typing import Literal, Optional

import tyro

from robokit import mdp
from robokit.env import Env, Reward
from robokit.helpers.rl import fastsac, ppo
from robokit.tasks.locomotion.joystick import G1, GO1


@dataclass
class Args:
    robot: tyro.conf.Positional[Literal["go1", "g1"]] = "go1"
    minutes: Optional[float] = None
    """Wall time to train, compilation included; by default 2 for the Go1, 5 for the G1."""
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
    env, minutes = Env(config), args.minutes or {"go1": 2.0, "g1": 5.0}[args.robot]
    if args.algo == "fastsac":
        policy = fastsac.train(env, minutes)
    else:
        policy = ppo.PPO(env).train(env, minutes)
    print(ppo.evaluate(env, policy))
