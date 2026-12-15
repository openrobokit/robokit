# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Train a velocity-following policy for a legged robot."""

from dataclasses import dataclass, replace
from typing import Literal

import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo
from robokit.tasks.locomotion.a1_velocity import A1_ROUGH_VELOCITY, A1_VELOCITY
from robokit.tasks.locomotion.anymal_bd_velocity import (
    ANYMAL_B_ROUGH_VELOCITY,
    ANYMAL_B_VELOCITY,
    ANYMAL_D_ROUGH_VELOCITY,
    ANYMAL_D_VELOCITY,
)
from robokit.tasks.locomotion.anymal_episode_velocity import ANYMAL_C_EPISODE_VELOCITY, ANYMAL_C_ROUGH_EPISODE_VELOCITY
from robokit.tasks.locomotion.anymal_velocity import ANYMAL_C_ROUGH_VELOCITY, ANYMAL_C_VELOCITY
from robokit.tasks.locomotion.cassie_velocity import CASSIE_ROUGH_VELOCITY, CASSIE_VELOCITY
from robokit.tasks.locomotion.g1_depth_velocity import G1_DEPTH_VELOCITY
from robokit.tasks.locomotion.g1_velocity import G1_ROUGH_VELOCITY
from robokit.tasks.locomotion.go2_walk_stand import GO2_WALK_STAND
from robokit.tasks.locomotion.h1_velocity import H1_ROUGH_VELOCITY, H1_VELOCITY
from robokit.tasks.locomotion.spot_command_velocity import SPOT_COMMAND_VELOCITY
from robokit.tasks.locomotion.velocity import (
    GO1_ROUGH_VELOCITY,
    GO1_VELOCITY,
    GO2_ROUGH_VELOCITY,
    GO2_VELOCITY,
)


@dataclass
class Args:
    task: tyro.conf.Positional[
        Literal[
            "a1-flat",
            "a1-rough",
            "cassie-flat",
            "cassie-rough",
            "go1-flat",
            "go1-rough",
            "go2-flat",
            "go2-rough",
            "go2-walk-stand",
            "h1-flat",
            "h1-rough",
            "g1-rough",
            "g1-depth",
            "anymal-b-flat",
            "anymal-b-rough",
            "anymal-d-flat",
            "anymal-d-rough",
            "anymal-c-flat",
            "anymal-c-rough",
            "anymal-c-episode",
            "anymal-c-rough-episode",
            "spot-command",
        ]
    ] = "go2-flat"
    num_envs: int = 256
    minutes: float = 1.0
    physics: str = "mjwarp"
    renderer: str = "mujoco"


if __name__ == "__main__":
    args = tyro.cli(Args)
    config = {
        "a1-flat": A1_VELOCITY,
        "a1-rough": A1_ROUGH_VELOCITY,
        "cassie-flat": CASSIE_VELOCITY,
        "cassie-rough": CASSIE_ROUGH_VELOCITY,
        "go1-flat": GO1_VELOCITY,
        "go1-rough": GO1_ROUGH_VELOCITY,
        "go2-flat": GO2_VELOCITY,
        "go2-rough": GO2_ROUGH_VELOCITY,
        "go2-walk-stand": GO2_WALK_STAND,
        "h1-flat": H1_VELOCITY,
        "h1-rough": H1_ROUGH_VELOCITY,
        "g1-rough": G1_ROUGH_VELOCITY,
        "g1-depth": G1_DEPTH_VELOCITY,
        "anymal-b-flat": ANYMAL_B_VELOCITY,
        "anymal-b-rough": ANYMAL_B_ROUGH_VELOCITY,
        "anymal-d-flat": ANYMAL_D_VELOCITY,
        "anymal-d-rough": ANYMAL_D_ROUGH_VELOCITY,
        "anymal-c-flat": ANYMAL_C_VELOCITY,
        "anymal-c-rough": ANYMAL_C_ROUGH_VELOCITY,
        "anymal-c-episode": ANYMAL_C_EPISODE_VELOCITY,
        "anymal-c-rough-episode": ANYMAL_C_ROUGH_EPISODE_VELOCITY,
        "spot-command": SPOT_COMMAND_VELOCITY,
    }[args.task]
    env = Env(replace(config, num_envs=args.num_envs, physics=args.physics, renderer=args.renderer))
    try:
        actor = ppo.PPO(env).train(env, args.minutes)
        print(ppo.evaluate(env, actor))
    finally:
        env.close()
