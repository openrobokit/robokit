# /// script
# requires-python = ">=3.12"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Panda cabinet: a Franka Panda learns with PPO on 4096 MuJoCo Warp worlds to pull a drawer open to a random depth.

Usage:
    uv run src/robokit/examples/rl/gripper/03_panda_cabinet.py --minutes 5
"""

from dataclasses import dataclass, replace

import tyro

from robokit.env import Env
from robokit.helpers.rl import ppo, presets
from robokit.tasks.gripper.panda_cabinet import PANDA_CABINET
from robokit.tasks.gripper.panda_pick import BoxTarget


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
    env = Env(replace(PANDA_CABINET, num_envs=args.num_envs, physics=args.physics))
    learner = ppo.PPO(env, presets.panda_cabinet)
    policy = learner.train(env, args.minutes)
    box_target = env.component(BoxTarget)
    episode = PANDA_CABINET.terminations["timeout"].params["steps"]
    # the return per episode at each step's reward, and the share of worlds with the drawer open
    metrics = {"episode_reward": lambda: env.reward * episode, "opened": lambda: box_target.opened}
    print(ppo.evaluate(env, policy, metrics, steps=episode))
